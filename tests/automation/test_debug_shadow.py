"""Prove offline observation, risk escalation and independent review fail closed."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.api.task_monitor.remote_transport import task_key
from src.ops.debug_knowledge.audit import audit
from src.ops.debug_knowledge.gates import Assessment, Risk, Trial, decision, fingerprint
from src.ops.debug_knowledge.pipeline import KnowledgeStore, write_jsonl
from src.ops.debug_knowledge.routing import diagnose
from src.ops.debug_knowledge.scope import Scope, inspect_candidate
from src.ops.debug_knowledge.shadow import classify, collect, compare, compare_batch, observe
from src.ops.debug_knowledge.shadow_history import freeze, rollup

__all__ = ['GateTest', 'ObservationTest']


class GateTest(TestCase):
    def setUp(self):
        self.case = Assessment(Risk.R1, Risk.R1, Risk.R1, 'L2', True, True, True, True, 'Writer.plot', 'annotation')
        self.digest = fingerprint({'base': b'one', 'candidate': b'two', 'tests': b'frozen'})
        self.trial = Trial(self.digest, self.digest, 'reviewer', 'fixer', Risk.R1, Risk.R1, Risk.R1, Risk.R1,
                           frozenset({'original_input', 'old_failure', 'repaired', 'normal', 'boundary', 'errors_visible', 'existing_tests',
                                      'scope', 'individual', 'batch', 'release_base', 'previous_base',
                                      'performance', 'resources'}), agreed=True)

    def test_no_promotion_even_after_all_offline_checks(self):
        self.assertEqual(decision(self.case)['route'], '可隔离试修')
        result = decision(self.case, self.trial)
        self.assertEqual(result['route'], '离线验收通过')
        self.assertFalse(result['publication'])
        for field in self.trial.passed:
            trial = replace(self.trial, passed=self.trial.passed - {field})
            self.assertEqual(decision(self.case, trial)['route'], '撤下候选')

    def test_weak_evidence_and_unrelated_history_never_permit_trial(self):
        for change in (dict(same_cause=False), dict(level='L1'), dict(reproduced=False), dict(reversible=False),
                       dict(acceptance=False), dict(scope=''), dict(output=''), dict(history=None)):
            self.assertEqual(decision(replace(self.case, **change))['route'], '只读取证')

    def test_highest_risk_wins_and_cannot_be_downgraded(self):
        for key in ('history', 'impact'):
            self.assertEqual(decision(replace(self.case, **{key: Risk.R3}), self.trial)['risk'], 'R3')
        for key in ('review', 'cumulative', 'diff', 'dependencies'):
            result = decision(self.case, replace(self.trial, **{key: Risk.R2}))
            self.assertTrue(result['underestimated'])
            self.assertEqual(result['route'], '仅建议方向')
        for effect in ('race', 'performance_policy', 'timing', 'retry', 'queue', 'data_write', 'trading', 'acceptance'):
            self.assertEqual(decision(replace(self.case, effects=(effect,)))['route'], '仅建议方向')

    def test_independence_and_unchanged_evidence_required(self):
        for change in (dict(reviewer='fixer'), dict(agreed=False), dict(reviewed=''),
                       dict(digest=fingerprint({'base': b'one', 'candidate': b'two', 'tests': b'edited'}))):
            self.assertEqual(decision(self.case, replace(self.trial, **change))['route'], '撤下候选')

    def test_audit_binds_evidence_and_review_to_one_candidate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = dict(state='confirmed', status='已验证', level='L2', risk='R1', cause='图例缺失',
                         action='补齐图例', reason='', confirmation='codex:project:turn', repair='git:fix',
                         verification='test:verified')
            record = dict(id='case', **entry, decisions=[entry], evidence=['codex:project:turn', 'git:fix', 'test:verified'])
            write_jsonl(root / 'cases.jsonl', [record])
            folder = root / 'phase2' / 'trials' / 'plot'
            plan = dict(case='case', path='writer.py', owner='Writer', method='plot', allowed_calls=[], outputs=['emit'],
                        impact='R1', proposal='R1', same_cause=True, reproduced=True, reversible=True, acceptance=True,
                        allowed_output='label', effects=[], author='fixer')
            write_jsonl(folder / 'assessment.json', [plan])
            for version, label in [('before', 'old'), ('after', 'new')]:
                (folder / version).mkdir()
                (folder / version / 'writer.py').write_text(f'class Writer:\n    def plot(self): self.emit("{label}")')
            write_jsonl(folder / 'evidence' / 'receipt', [dict(test=True)])
            result = audit(root, 'plot')
            self.assertEqual(result['route'], '等待独立复核')
            review = dict(digest=result['digest'], reviewer='reviewer', risk='R1', diff='R1', dependencies='R1',
                          cumulative='R1', passed=dict.fromkeys(self.trial.passed, 'receipt'), effects=[], agreed=True)
            write_jsonl(folder / 'review.json', [review])
            self.assertEqual(audit(root, 'plot')['route'], '离线验收通过')
            for state in ('pending', 'rejected', 'legacy'):
                write_jsonl(root / 'cases.jsonl', [dict(id='case', state=state, level='L3', risk='R1')])
                self.assertEqual(audit(root, 'plot')['route'], '撤下候选')
            write_jsonl(root / 'cases.jsonl', [record])
            (folder / 'evidence' / 'receipt').write_text('changed')
            self.assertEqual(audit(root, 'plot')['route'], '撤下候选')
            with self.assertRaises(ValueError):
                audit(root, '../plot')

    def test_swallow_removed_output_changed_guard_and_extra_file_rejected(self):
        scope = Scope('writer.py', 'Writer', 'plot', frozenset(), ('emit',))
        prefix = b'class Writer:\n    def plot(self, item):\n        assert item\n        '
        old = {'writer.py': prefix + b'self.emit(item)\n', 'test.py': b'assert True'}
        for mutation in (b'pass', b'try:\n            self.emit(item)\n        except Exception:\n            pass',
                         b'return', b'self.write(item)', b'self.emit(item)\n        self.send(item)'):
            new = old | {'writer.py': prefix + mutation + b'\n'}
            self.assertTrue(inspect_candidate(old, new, scope)[1])
        for new in (old | {'test.py': b''}, old | {'writer.py': old['writer.py'].replace(b'assert item', b'pass')}):
            self.assertTrue(inspect_candidate(old, new, scope)[1])


class ObservationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.host = self.base / 'live' / 'test'
        self.host.mkdir(parents=True)
        (self.host / 'heartbeat.json').write_text('{"sampled_at":49}')
        self.tasks = []

    def add(self, identity, message, status='error', links=(), end=20):
        key = task_key(identity)
        row = dict(task_id=identity, key=key, script='task', cmd='watchdog / scheduler', start_time=end-2,
                   end_time=end, status=status, linked_ids=links)
        self.tasks.append(row)
        directory = self.host / 'tasks' / key
        directory.mkdir(parents=True)
        data = message.encode()
        mid = len(data)//2
        segments = []
        for i, (start, stop) in enumerate(((0, mid), (mid, len(data)))):
            name = f'{i}.bin'
            (directory / name).write_bytes(data[start:stop])
            segments.append(dict(start=start, end=stop, generation=0, file=name))
        (directory / 'manifest.json').write_text(json.dumps(dict(row, segments=segments, generation=0,
                                                                  offset=len(data), complete=True, gap=False)))
        (self.host / 'index.json').write_text(json.dumps(dict(tasks=self.tasks, host='test')))
        return directory

    def read(self):
        return collect(self.base / 'live', self.base / 'mail', 10, 50)

    def test_no_double_counting_no_implicit_recovery_or_source_write(self):
        msg = 'Code version: 0.8.2.1\nGit commit: abcdef012\nCannot calculate adjprice at 20261221: duplicate previous securities'
        self.add('parent', '', links=['child'])
        self.add('child', msg)
        self.add('retry', msg, end=25)
        self.add('other', msg.replace('0.8.2.1', '0.8.2.2'), end=28)
        self.add('success', '', 'complete', end=30)
        self.add('outside', msg, end=9)
        original = {p: p.read_bytes() for p in self.host.rglob('*') if p.is_file()}
        rows, _ = self.read()
        self.assertEqual(len(rows), 4)
        groups = classify(rows, self.base / 'absent')
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[0]['attempts']), 2)
        self.assertEqual(groups[0]['commit'], 'abcdef012')
        self.assertEqual(groups[0]['recovery'], '未验收')
        self.assertTrue(groups[0]['later_success'])
        self.assertEqual(original, {p: p.read_bytes() for p in self.host.rglob('*') if p.is_file()})

    def test_success_with_warnings_and_actual_disclosure_key(self):
        msg = 'Financial PIT conflict income/eps secid=123456 end=20251231 ann=20260315 candidates=(1,2)\n'
        self.add('task', msg + msg.replace('(1,2)', '(1,3)') + msg.replace('0315', '0316') +
                 'Financial PIT conflicts in this segment — distinct=2\nmaster_daily unavailable at 20261221', 'complete')
        groups = classify(self.read()[0], self.base / 'cases')
        self.assertEqual(len(groups), 3)
        self.assertEqual(sum(g['route'] == 'PIT 独立取证' for g in groups), 2)
        self.assertFalse(any(g['publication'] for g in groups))

    def test_financial_version_report_distinguishes_actions_from_watch_items(self):
        text = (
            'Financial PIT conflict income/_whole_row secid=123456 end=20251231 ann=20260315 '
            'candidates=(a,b) fields=ebit|ebitda\n'
            'Financial supplement evidence changed income secid=654321 end=20251231 ann=20260315\n'
            'Financial vendor disappearance income/20251231: 2 held for review\n'
            'Financial vendor dates balance/20251231: 1 invalid or before period\n'
            'Financial vendor candidates income/20251231: 2 new, 3 changed fields, review: delta.json\n'
            'financial/income/20251231: 300 observed rows, 2 new versions, 0 disappeared\n'
        )
        self.add('task', text + text, 'complete')
        groups = classify(self.read()[0], self.base / 'cases')
        self.assertEqual(len(groups), 5)
        self.assertEqual({g['title'] for g in groups if g['report_section'] == '持续关注'},
                         {'财务供应商撤行待核', '财务供应商候选变化'})
        self.assertEqual(sum(g['report_section'] == '待处理' for g in groups), 3)
        self.assertEqual({g['route'] for g in groups}, {'PIT 独立取证'})
        self.assertFalse(any(g['publication'] for g in groups))
        self.assertEqual({g['report_section'] for g in rollup(groups)}, {'持续关注', '待处理'})

    def test_missing_segment_does_not_exonerate_an_error(self):
        directory = self.add('err', 'original failure')
        (directory / '1.bin').unlink()
        rows, gaps = self.read()
        self.assertTrue(gaps)
        self.assertFalse(rows[0]['complete'])
        self.assertEqual(classify(rows, self.base / 'absent')[0]['route'], '只读取证')

    def test_human_comparison_excludes_changed_revisions(self):
        file = self.base / 'labels.jsonl'
        write_jsonl(file, [dict(revision='old', risk='R3', route='仅建议方向')])
        group = dict(revision='old', risk='R1', route='可隔离试修')
        stats = compare([group | {'revision': 'new'}], file)
        self.assertEqual(stats['compared'], 0)
        self.assertEqual(compare([group], file)['underestimated'], 1)

    def test_independent_comparison_does_not_rescan_or_ignore_truncation(self):
        folder = self.base / 'phase2' / 'observation'
        batch = folder / '20261221T010203000000Z'
        write_jsonl(batch / 'summary.json', [dict(human=dict(total=1), sources=dict(task=1))])
        write_jsonl(batch / 'groups.jsonl', [dict(revision='r', risk='R1', route='可隔离试修')])
        write_jsonl(batch / 'runs.jsonl', [dict(id='id', digest='hash')])
        write_jsonl(folder / 'human.jsonl', [dict(revision='r', risk='R2', route='仅建议方向')])
        self.assertEqual(compare_batch(self.base, batch.name)['unsafe_trial'], 1)
        (batch / 'runs.jsonl').unlink()
        with self.assertRaises(ValueError):
            compare_batch(self.base, batch.name)

    def test_recovery_receipts_cannot_close_unverified_partitions_or_other_attempts(self):
        head = 'Announcement update incomplete\nAnnouncement recovery '
        self.add('first', head + '1/2 complete: bse/day=direct', 'complete')
        self.add('next', head + '1/1 complete: bse/day=direct', 'complete', end=30)
        group = classify(self.read()[0], self.base / 'absent')[0]
        self.assertEqual(sorted(group['receipts'].values()), ['', 'bse/day=direct'])
        self.assertEqual(group['recovery'], '待核补抓回执及分区')

    def test_similar_and_rejected_proposals_cannot_mix(self):
        self.add('download', 'Announcement update incomplete', 'complete')
        path = self.base / 'cases.jsonl'
        entry = dict(state='confirmed', status='验证通过', level='L2', risk='R2', cause='公告分区未齐',
                     action='核对回执', reason='', confirmation='codex:p:t', repair='git:fix', verification='test:ok')
        record = dict(id='verified', title='公告抓取', **entry, decisions=[entry], evidence=['codex:p:t', 'git:fix', 'test:ok'])
        write_jsonl(path, [record, dict(record, id='rejected', state='rejected'),
                           dict(id='old', title='公告分区未齐', level='L3'),
                           dict(record, id='unrelated', title='财务分区缺失', domain='财务')])
        group = classify(self.read()[0], path)[0]
        self.assertEqual(group['similar'], ['verified'])
        self.assertEqual(group['avoid'], ['rejected'])
        self.assertEqual(group['leads'], ['old'])

    def test_parent_log_cannot_hide_missing_child_or_an_unreported_incident(self):
        self.add('parent', 'parent complete', 'complete', links=['child'])
        rows, gaps = self.read()
        self.assertTrue(gaps)
        self.assertFalse(rows[0]['complete'])
        labels = self.base / 'labels.jsonl'
        write_jsonl(labels, [dict(run=rows[0]['id'], digest=rows[0]['digest'], incident=True)])
        self.assertEqual(compare([], labels, rows)['missed_runs'], 1)

    def test_different_launch_commits_never_collapse_to_one_or_fall_back_to_output(self):
        self.add('parent', 'Git commit: abcdef01', links=['child'])
        self.add('child', 'Code version: 0.8.2')
        for index, row in enumerate(self.tasks):
            row['launch'] = dict(version='0.8.2', base_version='0.8.2', experimental_revision=0,
                                 commit=str(index) * 40, dirty=False)
        (self.host / 'index.json').write_text(json.dumps(dict(tasks=self.tasks, host='test')))
        row = self.read()[0][0]
        self.assertEqual((row['version'], row['commit'], row['identity']), ('', '', 'conflict'))
        self.assertEqual(len(row['launches']), 2)
        self.tasks[1].pop('launch')
        (self.host / 'index.json').write_text(json.dumps(dict(tasks=self.tasks, host='test')))
        self.assertEqual(self.read()[0][0]['identity'], 'incomplete')

    def test_training_fix_requires_original_test_and_retry_evidence(self):
        self.add('test', 'get_quote_ret\nValueError: cannot reindex on an axis with duplicate labels')
        self.add('other', 'other model completed', 'complete', end=30)
        path = self.base / 'cases'
        group, = classify(self.read()[0], path)
        self.assertEqual(group['risk'], 'R3')
        self.assertEqual(group['recovery'], '未验收')
        self.assertIn('补测', group['acceptance'])
        self.assertIn('实际启动', group['acceptance'])
        self.assertIn('stage=2', str(diagnose(path, '训练测试失败')['分流指引']))

    def test_equal_size_listing_swap_is_high_risk_and_wait_is_not_cause(self):
        message = ('fit/holding changed during publication\nRuntimeError: financial_replay: '
                   'anndt_phigh/20251205 original partition also lacks listed securities')
        self.add('a', message)
        self.add('b', message, end=27)
        rows = self.read()[0]
        rows.append(dict(rows[0], id='mail', source='mail', status='unknown', text=message.splitlines()[1]))
        groups = classify(rows, self.base / 'cases')
        subjects = {r['title']: r for r in rollup(groups)}
        event = subjects['财务回放缺证券']
        self.assertEqual(event['counts'], {'task': 2, 'mail': 1})
        self.assertEqual(event['stops'], 2)
        self.assertEqual(event['risk'], 'R3')
        self.assertEqual(subjects['持仓发布等待']['stops'], 0)
        self.assertTrue(all(g['route'] == '仅建议方向' for g in groups))
        self.assertTrue(all(g['recovery'] == '未验收' for g in groups))

    def test_stock_differences_are_directional_even_on_nonfailed_tasks(self):
        pattern = 'Financial replay pending | liab_equ/20241231 incomplete financial replay universe '
        self.add('a', pattern + '(unexplained exits=[], entries=[1391]) | attempt=1', 'paused')
        self.add('b', pattern + '(1 missing, sample=[600898])', 'complete')
        self.add('c', pattern + '(unexplained exits=[603388], entries=[688795])', 'complete')
        self.add('d', pattern + 'after checking listings', 'complete')
        groups = classify(self.read()[0], self.base / 'cases')
        self.assertEqual(len(groups), 4)
        self.assertTrue(all(g['risk'] == 'R3' and list(g['roles'].values()) == ['分区待处理'] for g in groups))
        by_scope = {g['scope'].split('|', 1)[1]: g['blocker'] for g in groups}
        self.assertIn('原分区缺', by_scope['exits=[]|entries=[1391]'])
        self.assertIn('重算缺', by_scope['[600898]'])
        self.assertIn('重算缺', by_scope['exits=[603388]|entries=[688795]'])
        self.assertIn('原分区缺', by_scope['exits=[603388]|entries=[688795]'])

    def test_an_earlier_error_does_not_suppress_unrelated_final_exception(self):
        self.add('a', 'ValueError: factor/20250101 original partition also lacks listed securities\n'
                 'RuntimeError: unrelated failure')
        groups = {g['title']: g for g in classify(self.read()[0], self.base / 'cases')}
        self.assertIn('unrelated failure', groups['未归类失败']['scope'])
        self.assertEqual(list(groups['财务回放缺证券']['roles'].values()), ['线索'])

    def test_start_line_exemption_requires_success_and_preserves_subsequent_errors(self):
        msg = '26-12-23 14:03:14|CRITICAL  |: Training schedule model list example started'
        self.add('normal', msg, 'complete')
        self.add('warning', msg + '\nERROR: missing report', 'complete')
        self.add('failed', msg, 'error')
        self.add('different', msg + ' with errors', 'complete')
        self.add('gap', msg, 'complete')
        rows = self.read()[0]
        next(row for row in rows if row['id'] == task_key('gap'))['complete'] = False
        groups = classify(rows, self.base / 'cases')
        self.assertEqual({i for g in groups for i in g['attempts']},
                         {task_key(n) for n in ('warning', 'failed', 'different', 'gap')})
        self.assertIn('ERROR: missing report', [g['scope'] for g in groups])

    def test_group_by_business_day_without_losing_provenance_or_other_hosts(self):
        self.add('a', 'master_daily unavailable at 20261222', 'complete')
        row = self.read()[0][0]
        task = dict(row, task='daily_update')
        rows = [task, dict(task, id='second', task='daily_update_force', version='0.8.4'),
                dict(task, id='mail', source='mail'), dict(task, id='remote', host='other'),
                dict(task, id='next', text='master_daily unavailable at 20261223')]
        groups = classify(rows, self.base / 'cases')
        subjects = rollup(groups)
        self.assertEqual(len(groups), 5)
        self.assertEqual(len(subjects), 3)
        self.assertEqual(subjects[0]['counts'], {'task': 2, 'mail': 1})
        self.assertEqual(len(subjects[0]['groups']), 3)

    def test_legacy_first_judgment_retains_original_risk_and_unknown_hints(self):
        self.add('a', 'RuntimeError: financial_replay: factor/20251205 original partition also lacks listed securities')
        rows = self.read()[0]
        path = self.base / 'cases'
        groups = classify(rows, path)
        legacy = self.base / '20261222T064107680640Z'
        start = '2026-12-22T06:21:47+00:00'
        write_jsonl(legacy / 'summary.json', [dict(start=start, human=dict(total=1), sources=dict(task=1))])
        write_jsonl(legacy / 'runs.jsonl', rows)
        write_jsonl(legacy / 'groups.jsonl', [dict(id='old', title='未归类失败', scope=rows[0]['text'],
                    risk='R2', route='只读取证', revision='v1', attempts=[rows[0]['id']], similar=[])])
        first, _ = freeze(self.base / '20261224T060250783555Z', start, groups, {r['id']: r for r in rows}, path)
        self.assertEqual(first[0]['risk'], 'R2')
        self.assertIsNone(first[0]['knowledge'])
        self.assertIsNone(first[0]['avoid'])
        self.assertIsNone(first[0]['leads'])
        self.assertEqual(groups[0]['first_revisions'][rows[0]['id']], 'v1')
        self.assertEqual(groups[0]['risk'], 'R3')

    def test_first_judgment_survives_knowledge_refresh_and_new_evidence(self):
        store = KnowledgeStore.local()
        store.root = self.base / 'private'
        self.add('a', 'Announcement update incomplete', 'complete')
        row = self.read()[0][0]
        module = 'src.ops.debug_knowledge.shadow.'
        folder = store.root / 'phase2' / 'observation'
        start = '2026-12-22T01:00:00-05:00'
        write_jsonl(store.root / 'daily.json', [dict(pending=[dict(id='open', gap='待原构建详细测试'),
                                                              dict(id='other', gap='待发布')])])
        with (patch(module+'Config.load') as config, patch(module+'TaskArchive'), patch(module+'TASK_LOGS'),
              patch(module+'collect', side_effect=lambda *args: ([row.copy()], [])), patch(module+'time.time') as clock):
            config.return_value.results = self.base
            clock.return_value = 1798005600
            a = observe(store, hours=336, since=start)
            self.assertEqual(a['training_follow_up'], ['open'])
            file = folder / a['batch'] / 'groups.jsonl'
            before = file.read_bytes()
            group = json.loads(before)
            write_jsonl(folder / 'human.jsonl', [dict(revision=group['revision'], risk='R3', route='仅建议方向')])
            write_jsonl(store.root / 'cases.jsonl', [dict(id='next', title='公告分区未齐', level='L1')])
            clock.return_value += 30
            b = observe(store, hours=336, since=start)
            self.assertNotEqual(a['knowledge'], b['knowledge'])
            self.assertEqual(b['changes']['hints_only'], 1)
            self.assertEqual(b['changes']['revised'], 0)
            self.assertEqual(b['human']['compared'], 1)
            row.update(digest='new', text='Announcement update incomplete\nnew evidence')
            clock.return_value += 30
            c = observe(store, hours=336, since=start)
            self.assertEqual(c['changes']['revised'], 1)
            self.assertEqual(file.read_bytes(), before)
            first = json.loads((folder / c['batch'] / 'first.jsonl').read_text())
            self.assertEqual(first['batch'], a['batch'])
            self.assertEqual(first['leads'], [])
            stats = compare_batch(store.root, c['batch'])
            self.assertEqual(stats['compared'], 0)
            self.assertEqual(stats['first']['underestimated'], 1)
            clock.return_value += 30
            other = observe(store, hours=336, since='2026-12-22T02:00:00-05:00')
            self.assertEqual(other['changes']['new_runs'], 1)
            (folder / c['batch'] / 'first.jsonl').unlink()
            with self.assertRaises(ValueError):
                compare_batch(store.root, c['batch'])

    def test_fixed_window_catches_late_records_and_stops_at_fourteen_days(self):
        store = KnowledgeStore.local()
        store.root = self.base / 'private'
        start = '2026-12-22T01:00:00-05:00'
        module = 'src.ops.debug_knowledge.shadow.'
        with (patch(module+'Config.load') as config, patch(module+'TaskArchive'), patch(module+'TASK_LOGS'),
              patch(module+'collect', return_value=([], [])) as reader, patch(module+'time.time') as clock):
            config.return_value.results = self.base
            clock.return_value = 1798005600
            first = observe(store, hours=336, since=start)
            self.assertEqual(first['start'], '2026-12-22T06:00:00+00:00')
            self.assertEqual(reader.call_args.args[3], clock.return_value)
            clock.return_value += 20 * 86400
            last = observe(store, hours=336, since=start)
            self.assertEqual(last['start'], first['start'])
            self.assertEqual(last['end'], '2027-01-05T06:00:00+00:00')
            with self.assertRaises(ValueError):
                observe(store, hours=336, since='2026-12-22T06:00:00')
