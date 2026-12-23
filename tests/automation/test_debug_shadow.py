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
from src.ops.debug_knowledge.scope import Scope, inspect_candidate
from src.ops.debug_knowledge.shadow import classify, collect, compare, compare_batch, observe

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
