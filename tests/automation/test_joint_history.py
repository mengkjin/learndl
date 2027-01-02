"""Exercise joint acceptance, task-local holds and read-only downstream admission."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.data.util import residual_labels
from src.ops import history_control as history, joint_history as joint, maintenance_work as work
from src.ops.financial_replay_admission import JOB_KEY, REVIEWED_REPLAY, VALUES_HOLD
from src.ops.maintenance_jobs import ht_master
from src.ops.scheduling import data_maintenance as control
from src.proj import PATH
from src.shared.file_ops import file_sha256
from src.shared.numeric.return_version import RETURN_VERSION

__all__ = []


class JointHistoryTest(unittest.TestCase):
    def setUp(self):
        self.machine = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.machine / 'financial_version_replays' / history.GENERATION
        self.old = self.root.parent / 'v4'
        self.directory = self.machine / 'data-maintenance'
        self.batch = self.machine / 'acceptance'
        for folder in (self.old, self.root, self.batch):
            folder.mkdir(parents=True)
        self.enterContext(patch.object(work, 'runtime_dir', return_value=self.machine))
        self.enterContext(patch.object(control, 'runtime_dir', return_value=self.machine))
        self.enterContext(patch.object(PATH, 'lc_machine', self.machine))
        self.enterContext(patch('src.ops.financial_replay_plan.acceptance_batch', return_value=self.batch))
        with closing(work._db()):
            pass

    def test_hold_survives_reconcile_and_releases_only_the_target_compute_lease(self):
        worker = control.Checkpoint()
        self.addCleanup(worker.close)
        with (patch.object(control, '_system_request', return_value=None),
              patch.object(control, '_yield_reason', return_value=None), patch.object(worker, '_publish')):
            worker(task=history.HT, item='202104')
            history.set_hold(self.directory, pause=True)
            history.set_hold(self.directory, pause=True)
            worker.last_probe = 0
            with self.assertRaisesRegex(control.MaintenanceYield, 'Huatai operator hold'):
                worker(item='202105')
            self.assertFalse(worker.acquired)
            worker(task='other')
            self.assertTrue(worker.acquired)
        work.reconcile_continuous('a')
        with patch.object(work, '_declarations', return_value=dict(tasks=[
                dict(id=history.HT, revision=history.HT_KEY.split('/')[1], handler='src.anything:run')])):
            work.reconcile_continuous('b')
        self.assertTrue(history.held(self.directory))
        history.require_hold(self.directory)
        (self.directory / f'{control.TASK}.json').write_text(json.dumps(dict(task=history.HT)))
        with patch('src.ops.scheduling.run_store.active_runs', return_value=[dict(owner=control.TASK)]):
            with self.assertRaisesRegex(ValueError, 'not exited'):
                history.require_hold(self.directory)
        history.set_hold(self.directory, pause=False)
        self.assertFalse(history.held(self.directory))
        with self.assertRaises(ValueError):
            history.set_hold(self.directory, pause=False)

    def test_reviewed_hold_yields_at_boundary_without_completing_generation(self):
        from src.ops.financial_version_replay import _IsolatedCheckpoint

        class CheckpointProbe(_IsolatedCheckpoint):
            def __init__(self, root: Path):
                self.root = root
                self.calls: list[dict] = []

            def __call__(self, **position):
                self.calls.append(position)

        guard = CheckpointProbe(self.root)
        guard.check_before_risk()
        self.assertFalse(guard.calls)
        (self.root / history.BEFORE_RISK_HOLD).touch()
        with self.assertRaisesRegex(control.MaintenanceYield, 'before full CNE5'):
            guard.check_before_risk()
        self.assertEqual(guard.calls, [dict(stage='composite', item='hold before full CNE5')])
        self.assertFalse((self.root / 'computed.json').exists())
        (self.root / history.AFTER_PRICES_HOLD).touch()
        with self.assertRaisesRegex(control.MaintenanceYield, 'before components'):
            guard.check_after_prices()
        self.assertEqual(guard.calls[-1], dict(stage='adjfactor', item='hold after adjusted prices'))

    def test_continuous_compute_requires_owner_and_stops_at_price_hold(self):
        jobs = {job.identity: job for job in work._continuous()}
        compute = jobs[history.JOINT_COMPUTE]
        versions = jobs['financial_versions']
        selected = [versions, compute]
        state = {versions.key: ('complete', '', 0.)}
        self.assertEqual(work._remaining(selected, state)[compute.key], float('inf'))
        (self.root / history.MANAGED_OWNER).touch()
        self.assertEqual(work._remaining(selected, state)[compute.key], 0.)
        (self.root / history.AFTER_PRICES_HOLD).touch()
        self._ledger(self.root, ['adjfactor'])
        self.assertEqual(work._remaining(selected, state)[compute.key], float('inf'))

    def test_no_old_receipt_or_pending_release_opens_training(self):
        work.reconcile_continuous('head')
        jobs = {j.identity: j for j in work._continuous()}
        stock = jobs['factorseq_stock_blocks']
        gate = jobs[history.JOINT]
        (self.old / VALUES_HOLD).touch()
        states = {job.key: ('complete', '', 0.) for job in jobs.values()}
        states[JOB_KEY] = ('paused', '', 0.)
        del states[jobs['alpha158_backfill'].key]
        queue = work._remaining(list(jobs.values()), states)
        self.assertEqual({k for k, t in queue.items() if not t}, {jobs['alpha158_backfill'].key})
        self.assertEqual(queue[stock.key], float('inf'))
        with patch.object(work, 'release_id', return_value='publication'):
            states[gate.key] = ('complete', 'publication', 0.)
            states[history.HT_KEY] = ('paused', history.HOLD, float('inf'))
            queue = work._remaining(list(jobs.values()), states)
            self.assertNotIn(JOB_KEY, queue)
            self.assertEqual(queue[stock.key], 0.)
            self.assertEqual(queue[history.HT_KEY], float('inf'))
            with closing(work._db()) as db, db:
                db.execute("INSERT INTO work VALUES(?,?,'complete','publication',0)", (control.TASK, stock.key))
                db.commit()
                self.assertIsNotNone(work.continuous_wait_reason(stock.identity))
                db.execute("INSERT INTO work VALUES(?,?,'complete','publication',0)", (control.TASK, gate.key))
            self.assertIsNone(work.continuous_wait_reason(stock.identity))
        self.assertIsNotNone(work.continuous_wait_reason(stock.identity))

    def test_dispatch_only_once_per_publication_and_hold_survives_an_inflight_result(self):
        jobs = [j for j in work._continuous() if j.identity in (history.JOINT, history.HT)]
        jobs[0] = jobs[0]._replace(after=())
        calls = []

        def execute(job):
            calls.append(job.identity)
            if job.identity == history.HT and len(calls) == 2:
                history.set_hold(self.directory, pause=True)
            return 'complete', 'current'

        with patch.object(work, 'release_id', return_value='current'), patch.object(work, 'report'):
            with self.assertRaises(control.MaintenanceYield):
                work.run_work(control.TASK, jobs, execute, lambda: None)
            self.assertTrue(history.held(self.directory))
            work.run_work(control.TASK, jobs, execute, lambda: None)
            self.assertEqual(calls, [history.JOINT, history.HT])
            history.set_hold(self.directory, pause=False)
            work.run_work(control.TASK, jobs, execute, lambda: None)
            work.run_work(control.TASK, jobs, execute, lambda: None)
            self.assertEqual(calls, [history.JOINT, history.HT, history.HT])

    def test_ht_verifies_six_panels_without_writing(self):
        with (patch.object(ht_master, 'CALENDAR') as calendar, patch.object(ht_master, 'read_panel') as read,
              patch.object(ht_master, '_stamps', return_value={'path': 1}),
              patch.object(ht_master, 'release_id', side_effect=['', 'same', 'same', 'same', 'same', 'new', 'new'])):
            calendar.range.return_value.tolist.return_value = [ht_master.HT_START, ht_master.HT_END]
            self.assertEqual(ht_master.run(lambda **p: None, 0)[0], 'waiting on data')
            read.assert_not_called()
            self.assertEqual(ht_master.run(lambda **p: None, 0)[0], 'complete')
            self.assertEqual(ht_master.run(lambda **p: None, 0)[0], 'complete')
            self.assertEqual(read.call_count, 12)
            self.assertEqual(ht_master.run(lambda **p: None, 0)[0], 'complete')
            self.assertEqual(read.call_count, 24)

    def _ledger(self, root, phases):
        path = root / 'runtime' / self.machine.name / REVIEWED_REPLAY / 'progress.sqlite'
        path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE checkpoints(stage, item, value)')
            for name in phases:
                db.execute("INSERT INTO checkpoints VALUES(?,?,'true')", (f'{REVIEWED_REPLAY}_{name}/complete', name))

    def _publish(self):
        root, old, batch = self.root, self.old, self.batch
        hold = dict(operator_hold=True, stage='values', done=3, total=3)
        for name in [VALUES_HOLD, 'paused.json']:
            (old / name).write_text(json.dumps(hold))
        evidence = [VALUES_HOLD, 'comparison.json', 'operator-start.json', 'progress.json', 'values-review.md']
        for name in evidence[1:]:
            (old / name).write_text(name)
        (root / 'comparison.json').write_text('{}')
        policy = file_sha256(root / 'comparison.json')
        approval = dict(approved=True, operator='reviewer', publish_old=False, target=history.GENERATION,
                        target_policy=policy, evidence={k: file_sha256(old / k) for k in evidence})
        (old / 'values-handoff.json').write_text(json.dumps(approval))
        self._ledger(old, ['values'])
        self._ledger(root, list(history.phase_summary(root))[:-1])
        returns = dict(plan='plan', return_version=RETURN_VERSION, adjfactor_mode='reviewed',
                       residual_policy='holding_complete_v1')
        computed = dict(state='complete', factor_sequence='checked', commit='commit', source='snapshot',
                        through=20261225, policy=policy, returns=returns)
        (root / 'computed.json').write_text(json.dumps(computed))
        (root / 'value-review-scope').write_text('scope')
        for name in (*joint._EVIDENCE, 'publications.jsonl', 'coverage.jsonl', 'price-sources.jsonl',
                     'price-comparison.jsonl'):
            (batch / name).write_text(name)
        summary = dict(status='verified', snapshot='snapshot', through=20261225, scope='scope', commit='commit',
                       full_cne5=True, ht_panel_dates=dict(total=24732), returns=returns,
                       publications_sha256=file_sha256(batch / 'publications.jsonl'),
                       price_sources_sha256=file_sha256(batch / 'price-sources.jsonl'))
        (batch / 'summary.json').write_text(json.dumps(summary))
        plan = dict(scope='scope', summary_sha256=file_sha256(batch / 'summary.json'),
                    inventory_sha256=file_sha256(batch / 'coverage.jsonl'),
                    price_comparison_sha256=file_sha256(batch / 'price-comparison.jsonl'))
        (batch / 'plan.json').write_text(json.dumps(plan))
        receipt = dict(generation=history.GENERATION, operator='reviewer', published=True, batch='verified',
                       handoff_sha256=history.handoff(root), computed_sha256=file_sha256(root / 'computed.json'),
                       summary_sha256=plan['summary_sha256'], plan_sha256=file_sha256(batch / 'plan.json'),
                       evidence={k: file_sha256(batch / k) for k in joint._EVIDENCE})
        (root / 'production.json').write_text(json.dumps(receipt))

    def test_manual_cutover_requires_two_distinct_approvals_and_unchanged_evidence(self):
        with self.assertRaises(ValueError):
            joint.verify_publication(self.machine)
        self._publish()
        with patch.object(residual_labels, 'ACTIVE_RESIDUAL_POLICY', residual_labels.ResidualPolicy.LEGACY):
            self.assertFalse(history.release_id(self.machine))
        self.enterContext(patch.object(residual_labels, 'ACTIVE_RESIDUAL_POLICY', residual_labels.ResidualPolicy.HOLDING))
        self.assertEqual(joint.verify_publication(self.machine), file_sha256(self.root / 'production.json'))
        for path in [self.batch / 'readback.md', self.batch / 'coverage.jsonl', self.old / 'values-review.md',
                     self.root / 'comparison.json', self.batch / 'summary.json', self.root / 'computed.json']:
            original = path.read_bytes()
            path.write_text('{"changed": true}')
            with self.assertRaises(ValueError, msg=path.name):
                joint.verify_publication(self.machine)
            path.write_bytes(original)
        (self.root / 'revoked').touch()
        self.assertFalse(history.release_id(self.machine))


if __name__ == '__main__':
    unittest.main()
