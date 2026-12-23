"""Regression tests for the machine-local troubleshooting index."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops.debug_knowledge.knowledge import archive_case, archive_confirmed, search_cases, search_pit, validate
from src.ops.debug_knowledge.pipeline import KnowledgeStore, batches, ingest, inventory, read_jsonl, screen, write_jsonl
from src.ops.debug_knowledge.routing import diagnose, question_sheet, score_routes
from src.ops.debug_knowledge.screening import screen_turn, scrub
from src.ops.debug_knowledge.sources import CodexHistory, Thread, Turn


class DebugKnowledgeTest(unittest.TestCase):
    def test_confirmed_archive_checks_origin_and_merges_retries(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = CodexHistory(root, root)
            store = KnowledgeStore(root, source)
            case: dict[str, object] = dict(id='LD-001', title='任务中断', date='2026-12-22',
                                          domain='维护', category='软件', cause='版本冲突', action='修正判断',
                                          status='本地', level='L2', risk='R2', image=False)
            turn = Turn('round', '2026-12-22', users=['同意上述修正'], final_reply='已通过验收')
            refs = dict(confirmation='codex:project:round', excerpt='同意上述修正',
                        repair='git:abc', verification='local:test')
            with (patch.object(source, 'discover', return_value=([Thread('project', turn.date)], {})),
                  patch.object(source, 'turns', return_value=[turn])):
                for bad in (dict(excerpt='已通过验收'), dict(confirmation='codex:child:round'),
                            dict(verification=''), dict(repair='local:test')):
                    with self.assertRaises(ValueError):
                        archive_confirmed(store, case, **(refs | bad))
                path = root / 'cases.jsonl'
                self.assertFalse(path.exists())
                self.assertTrue(archive_confirmed(store, case, **refs))
                self.assertFalse(archive_confirmed(store, case, **refs))
                with self.assertRaises(ValueError):
                    archive_confirmed(store, {**case, 'title': '另一故障'}, **refs)
                self.assertTrue(archive_confirmed(store, {**case, 'level': 'L3'},
                                                  acceptance='task:receipt', **refs))
                row, = read_jsonl(path)
                self.assertEqual(row['evidence'], ['codex:project:round', 'git:abc', 'local:test', 'task:receipt'])
                self.assertEqual(row['level'], 'L3')
                self.assertNotIn('同意上述修正', path.read_text())

    def test_full_archive_preserves_negative_evidence_and_never_promotes_by_silence(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = CodexHistory(root, root)
            store = KnowledgeStore(root, source)
            path = root / 'cases.jsonl'
            case: dict[str, object] = dict(id='LD-101', title='公告下载超时', date='2026-12-21',
                domain='公告', category='运维', cause='代理超时', action='串行下载', level='L1',
                status='已定位', risk='R2', image=True, evidence=['log:original'], checks='对比吞吐和分区')
            with self.assertRaises(ValueError):
                archive_case(store, {**case, 'evidence': []}, state='pending')
            self.assertTrue(archive_case(store, case, state='pending'))
            self.assertFalse(archive_case(store, case, state='pending'))
            self.assertFalse(search_cases(path, 'LD-101', use='reference'))
            self.assertEqual(search_cases(path, '公告', state='pending')[0]['checks'], '对比吞吐和分区')
            self.assertEqual(validate(store)['follow_up'], ['LD-101'])
            turn = Turn('answer', '2026-12-22', users=['明确同意上述方案'])
            refs = dict(confirmation='codex:project:answer', excerpt='同意上述方案')
            proof = dict(repair='git:fix', verification='tests:passed')
            with (patch.object(source, 'discover', return_value=([Thread('project', turn.date)], {})),
                  patch.object(source, 'turns', return_value=[turn])):
                self.assertTrue(archive_case(store, case, state='confirmed', **refs))
                self.assertFalse(search_cases(path, '公告', use='reference'))
                verified = {**case, 'level': 'L2'}
                self.assertTrue(archive_case(store, verified, state='confirmed', **refs, **proof))
                self.assertEqual(search_cases(path, '公告', use='reference')[0]['level'], 'L2')
                accepted = {**case, 'level': 'L3'}
                for missing in ('', 'tests:passed'):
                    with self.assertRaises(ValueError):
                        archive_case(store, accepted, state='accepted', acceptance=missing, **refs, **proof)
                self.assertTrue(archive_case(store, accepted, state='accepted', acceptance='task:ok', **refs, **proof))
                self.assertEqual(validate(store)['follow_up'], [])
                with self.assertRaises(ValueError):
                    archive_case(store, accepted, state='rejected', reason='吞吐退化')
                self.assertTrue(archive_case(store, accepted, state='rejected', reason='吞吐退化',
                                             counterevidence='task:regression'))
                self.assertFalse(archive_case(store, verified, state='confirmed', **refs, **proof))
                with self.assertRaises(ValueError):
                    archive_case(store, verified, state='confirmed', repair='git:other', verification='test:x', **refs)
            row, = search_cases(path, '退化', use='avoid')
            self.assertEqual(len(read_jsonl(path)), 1)
            self.assertEqual(row['evidence'], ['log:original', 'codex:project:answer', 'git:fix', 'tests:passed',
                                               'task:ok', 'task:regression'])
            self.assertFalse(search_cases(path, '公告', use='reference'))
            self.assertEqual(validate(store)['states'], {'rejected': 1})
            task = diagnose(path, '公告')
            self.assertIn('吞吐退化', str(task['反例，禁止复用']))
            self.assertNotIn('task:regression', str(task))
            self.assertFalse(task['已验证参考，仍需同因复核'])
            self.assertNotIn('同意上述方案', path.read_text())
            write_jsonl(path, [{**row, 'state': 'accepted'}])
            self.assertFalse(search_cases(path, '公告', use='reference'))
            self.assertTrue('Decision' in str(validate(store)['errors']))

    def test_snapshot_keeps_legacy_diagnostic_and_blind_data_separate(self) -> None:
        from src.ops.debug_knowledge.report import refresh

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = KnowledgeStore(root, CodexHistory(root, root))
            case = dict(id='EX-100', title='分区缺失', date='2026-12-22', level='L3', category='数据',
                        domain='日更', cause='超时', action='复查', status='恢复', evidence=['log:1'])
            write_jsonl(root / 'cases.jsonl', [case])
            write_jsonl(root / 'pit.json', [[dict(id='disclosure')]])
            self.assertEqual(refresh(store), {'cases': 1, 'pit': 1})
            self.assertFalse(search_cases(root / 'cases.jsonl', 'EX-100', use='reference'))
            with closing(sqlite3.connect(root / 'knowledge.sqlite')) as db:
                self.assertEqual(db.execute("SELECT json_extract(data,'$.use') FROM records WHERE kind='case'").fetchone(),
                                 ('diagnosis',))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM records WHERE kind='blind'").fetchone(), (0,))
            self.assertFalse((root / 'evaluation.json').exists())

    def test_category_report_embeds_only_safe_summary_fields(self) -> None:
        from src.ops.debug_knowledge.report import _atlas

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            _atlas(path, [{'title': '</script><b>sample', 'source': 'private-id', 'evidence': ['private-ref']}])
            html = (path / 'atlas.html').read_text(encoding='utf-8')
            self.assertNotIn('private-id', html)
            self.assertNotIn('private-ref', html)
            self.assertNotIn('</script><b>sample', html)
            self.assertIn(r'\u003c/script>', html)
            self.assertNotIn('@@CASES@@', html)

    def test_diagnosis_limits_precedents_and_omits_private_references(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cases.jsonl'
            write_jsonl(path, [{'id': 'EX-001', 'title': '验收失败', 'evidence': ['codex:private']}])
            task = diagnose(path, '验收失败')
            self.assertNotIn('codex:private', str(task))
            self.assertIn('EX-001', str(task))
            self.assertIn('触发条件', str(task['分流指引']))
            self.assertEqual(diagnose(path, 'EX-777')['仅供比对的旧案'], [])
            with self.assertRaises(ValueError):
                diagnose(path, ' ')

    def test_separate_replay_from_new_questions_and_reject_bad_responses(self) -> None:
        rows: list[dict[str, object]] = [
            dict(id='hidden1', group='old', q='问题一', expected='待查', cause='secret1'),
            dict(id='hidden2', group='new', q='问题二', expected='软件', cause='secret2'),
        ]
        for guided in (True, False):
            sheet = question_sheet(rows, guided=guided)
            self.assertNotIn('hidden', sheet)
            self.assertNotIn('secret', sheet)
            self.assertEqual(sheet.splitlines()[-2:], ['1. 问题一', '2. 问题二'])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / 'questions.jsonl', rows)
            (root / 'control.txt').write_text('2｜数据｜检查源表\n1｜待查｜需对照原始记录')
            answer = root / 'guided.txt'
            answer.write_text('1｜待查｜待证\n2｜软件｜检查逻辑')
            _, stats = score_routes(root)
            self.assertEqual((stats['old_control'], stats['new_control'], stats['new_guided']), (1, 0, 1))
            for bad in ('', '1｜待查｜待证', '1｜待查｜待证\n1｜软件｜复核', '1｜无效｜待证\n2｜软件｜复核'):
                answer.write_text(bad)
                with self.assertRaises(ValueError):
                    score_routes(root)

    def test_screenshot_exit_code_and_context_scrubbing(self) -> None:
        raw = (
            '# Applications mentioned by the user:\n'
            '<appshot>PRIVATE APP TEXT</appshot>\n'
            '## My request:\n见截图'
        )
        answer = scrub('返回码 `1` 的原因已确认。Watchdog 状态查询读取的是本机。\n/tmp/private-machine-path/log')
        candidate, _ = screen_turn(
            key='round', date='2026-12-21', user=scrub(raw), first='截图里返回码 `1`',
            answer=answer, image=True, source='codex:test:turn',
        )
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate['user'], '见截图')
        self.assertEqual(candidate['category'], 'operations')
        self.assertNotIn('private-machine-path', candidate['answer'])
        self.assertNotIn('password123', scrub('Authorization: Bearer password123'))

    def test_generic_review_and_knowledge_discussion_leave_index_only(self) -> None:
        for text, reason in (
            ('请审查升级流程，构造任务失败的假设', 'review-or-hardening'),
            ('当前需要讨论排错知识库，处理训练失败', 'knowledge-work'),
            ('请修改任务说明和生产模型参数', 'low-signal'),
        ):
            with self.subTest(text=text):
                record, actual = screen_turn(
                    key='round', date='2026-12-21', user=text, first='收到',
                    answer='我已检查模型入口和配置。', image=False, source='codex:test:turn',
                )
                self.assertIsNone(record)
                self.assertEqual(actual, reason)

    def test_local_history_incremental_index_and_retrieval(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / '.codex'
            home.mkdir()
            project = root / 'learndl'
            thread = '00000000-0000-0000-0000-000000000001'
            child = '00000000-0000-0000-0000-000000000002'
            other = '00000000-0000-0000-0000-000000000003'
            date = '2026-12-21T15:00:00Z'
            dated = 1797865200
            rollouts = home / 'archived_sessions'
            rollouts.mkdir()
            rollout = rollouts / f'rollout-2026-12-21T15-00-00-{thread}.jsonl'
            with closing(sqlite3.connect(home / 'state_5.sqlite')) as db, db:
                db.executescript("""
                    CREATE TABLE threads(id, rollout_path, updated_at, created_at, cwd, source, archived);
                    CREATE TABLE thread_spawn_edges(child_thread_id);
                """)
                db.executemany('INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?)', [
                    (thread, str(rollout), dated, dated, str(project), 'cli', 1),
                    (child, '', dated, dated, str(project), 'exec', 0),
                    (other, '', dated, dated, str(root / 'other'), 'cli', 0),
                ])
                db.execute('INSERT INTO thread_spawn_edges VALUES (?)', (child,))
            with closing(sqlite3.connect(home / 'thread_history_1.sqlite')) as db, db:
                db.executescript("""
                    CREATE TABLE thread_history_projection_state(
                        thread_id, next_rollout_byte_offset, next_rollout_ordinal,
                        items_revision, items_revision_byte_offset);
                    CREATE TABLE thread_items(
                        thread_id, turn_id, item_id, item_type, item_json, rollout_ordinal, created_at_ms);
                    CREATE TABLE thread_turns(thread_id, turn_id, final_agent_item_id, started_at);
                """)
                db.execute(
                    'INSERT INTO thread_history_projection_state VALUES (?, ?, ?, ?, ?)',
                    (thread, 10, 1, 'revision', 0),
                )
                db.execute('INSERT INTO thread_turns VALUES (?, ?, ?, ?)', (thread, 'round-one', 'reply', dated))
                db.executemany('INSERT INTO thread_items VALUES (?, ?, ?, ?, ?, ?, ?)', [
                    (thread, 'round-one', 'query', 'userMessage', json.dumps({
                        'content': [{'type': 'text', 'text': '邮件发送失败'}],
                    }), 1, dated * 1000),
                    (thread, 'round-one', 'reply', 'agentMessage', json.dumps({
                        'text': 'SMTP 邮件发送失败的原因是附件校验拒绝了本次投递。',
                    }), 2, dated * 1000),
                    (thread, 'round-one', 'internal', 'reasoning', json.dumps({
                        'text': 'INTERNAL REASONING',
                    }), 3, dated * 1000),
                    (thread, 'round-two', 'query', 'userMessage', json.dumps({
                        'content': [{'type': 'text', 'text': 'PRIVATE LOW SIGNAL'}],
                    }), 4, dated * 1000),
                ])

            def event(kind: str, payload: dict[str, object]) -> dict[str, object]:
                return {'timestamp': date, 'type': kind, 'payload': payload}

            write_jsonl(rollout, [
                event('session_meta', {'id': thread, 'cwd': str(project), 'source': 'cli'}),
                event('event_msg', {'type': 'task_started', 'turn_id': 'round-one'}),
                event('response_item', {'type': 'message', 'role': 'user',
                                        'content': [{'type': 'input_text', 'text': '邮件发送失败'}]}),
                event('event_msg', {'type': 'task_complete', 'turn_id': 'round-one'}),
                event('event_msg', {'type': 'task_started', 'turn_id': 'round-three'}),
                event('response_item', {'type': 'message', 'role': 'user',
                                        'content': [{'type': 'input_text', 'text': '日更任务卡住了'}]}),
                event('response_item', {'type': 'message', 'role': 'assistant', 'phase': 'final_answer',
                                        'content': [{'type': 'output_text', 'text': '日更任务超时，补抓已恢复。'}]}),
            ])
            store = KnowledgeStore(root / 'private', CodexHistory(home, project))
            self.assertEqual(inventory(store)['eligible_threads'], 1)
            self.assertEqual(ingest(store)['refreshed'], 1)
            self.assertEqual(ingest(store)['reused'], 1)
            self.assertEqual(screen(store)['candidates'], 2)
            data = (store.cache / f'{thread}.json').read_text()
            self.assertNotIn('PRIVATE LOW SIGNAL', data)
            self.assertNotIn('INTERNAL REASONING', data)
            self.assertEqual(batches(store, size=1)['candidates'], 2)
            candidates = read_jsonl(store.root / 'candidates.jsonl')
            self.assertEqual({row['source'] for row in candidates}, {
                f'codex:{thread}:round-one', f'codex:{thread}:round-three',
            })
            cases = store.root / 'cases.jsonl'
            write_jsonl(cases, [
                {'id': 'LD-001', 'title': '邮件发送失败', 'category': 'operations',
                 'cause': '附件校验拒绝 SMTP 发送', 'action': '核对邮件回执', 'status': 'verified',
                 'domain': 'mail', 'date': '2026-12-21', 'evidence': [f'codex:{thread}/round-one']},
                {'id': 'LD-002', 'title': '接口超时', 'category': 'operations',
                 'cause': '进程连接中断', 'action': '核对服务日志', 'status': 'verified',
                 'domain': 'data', 'date': '2026-12-21', 'evidence': [f'codex:{thread}/round-three']},
            ])
            self.assertEqual(validate(store)['errors'], [])
            from src.ops.debug_knowledge.pipeline import candidate_revision

            triage = store.root / 'triage.jsonl'
            reviewed = dict(id=candidates[0]['id'], revision=candidate_revision(candidates[0]),
                            decision='matched', case_id='LD-001', case_ids=['LD-001', 'LD-002'])
            write_jsonl(triage, [reviewed, {'id': 'stale', 'decision': 'pending'}])
            result = validate(store)
            self.assertEqual((result['matched'], result['pending'], result['unreviewed']), (1, 0, 1))
            self.assertEqual(result['errors'], [])
            write_jsonl(triage, [{**reviewed, 'case_ids': ['LD-001', 'LD-009']}])
            self.assertTrue(validate(store)['errors'])
            self.assertEqual(search_cases(cases, 'ld-001')[0]['id'], 'LD-001')
            self.assertEqual(len(search_cases(cases, 'LD-001')), 1)
            self.assertEqual(search_cases(cases, 'LD-099'), [])
            self.assertEqual(search_cases(cases, '邮件附件', limit=1)[0]['id'], 'LD-001')
            pit = store.root / 'pit.json'
            pit.write_text(json.dumps({'items': [
                {'company': '示例公司 000001', 'period': '2026-06-30', 'field': 'oper_rev',
                 'choice': '2026-08-27', 'evidence': '交易所公告', 'gap': '仍待核销'},
            ]}), encoding='utf-8')
            self.assertEqual(search_pit(pit, '000001 oper_rev')[0]['period'], '2026-06-30')

    def test_reviewed_excerpts_only_requeued_on_change(self) -> None:
        from src.ops.debug_knowledge.pipeline import candidate_revision

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = KnowledgeStore(root, CodexHistory(root, root))
            row: dict[str, object] = {'id': 'test', 'category': 'business', 'answer': '首次失败'}
            write_jsonl(root / 'candidates.jsonl', [row])
            write_jsonl(root / 'triage.jsonl', [{
                'id': 'test', 'decision': 'pending', 'revision': candidate_revision(row),
            }])
            self.assertEqual(batches(store)['queued'], 0)
            self.assertEqual(batches(store, include_reviewed=True)['queued'], 1)
            row['answer'] = '同一轮补充了新证据'
            write_jsonl(root / 'candidates.jsonl', [row])
            self.assertEqual(batches(store)['queued'], 1)
            self.assertEqual(read_jsonl(root / 'batches' / 'business-001.jsonl')[0]['revision'],
                             candidate_revision(row))
            with self.assertRaises(ValueError):
                ingest(store)
            self.assertEqual(read_jsonl(root / 'candidates.jsonl'), [row])

    def test_holdout_scoring_and_private_report_fields(self) -> None:
        from src.ops.debug_knowledge.report import _card, _score

        cases: list[dict[str, object]] = [
            {'id': '1', 'category': '软件', 'image': True, 'evidence': ['codex:thread/turn']},
        ]
        answer: dict[str, object] = {'id': '1', 'expected': '软件', 'a': '软件｜捕获', 'b': '待查｜未定位'}
        scored = _score(cases, [answer], [{'source': 'codex:thread:turn'}])
        self.assertEqual((scored['a'], scored['b'], scored['image_hits']), (1, 0, 1))
        with self.assertRaises(ValueError):
            _score(cases, [answer, answer], [])
        with self.assertRaises(ValueError):
            _score(cases, [dict(answer, expected='数据')], [])
        card = _card('1', '<script>unsafe</script>', '软件', [('原因', '</dd><iframe>')], 'javascript:void(0)')
        for marker in ('<script>', '<iframe>', 'javascript:'):
            self.assertNotIn(marker, card)

    def test_empty_user_and_late_screenshot_signal(self) -> None:
        row, _ = screen_turn(
            key='turn', date='2026-12-21', user='', first='看到了。', image=True,
            answer='模型训练记录。' * 100 + '出现 RuntimeError: no weight', source='codex:test:turn',
        )
        assert row is not None
        self.assertIn('later-symptom', row['signal'])
        self.assertIn('RuntimeError', row['answer'])
