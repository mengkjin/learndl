"""Acceptance checks for cooperative data maintenance and durable outcomes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from src.ops import maintenance_work as work
from src.ops.financial_replay_admission import JOB_KEY, PRIORITY_REQUEST, WAITING_FOR_BASELINE, priority_requested
from src.ops.scheduling import data_maintenance as control


__all__ = []


class DataMaintenanceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(work, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(control, 'runtime_dir', return_value=self.root))

    def test_admitted_v4_wakes_baseline_wait_without_erasing_other_retry_delays(self):
        identity, revision = JOB_KEY.split('/')
        parent = work.Job('financial_versions', 'v1', '')
        v4 = work.Job(identity, revision, '', (parent.identity,))
        other = work.Job('ht_master_backfill', 'v1', '')
        states = {parent.key: ('complete', '', 0.), JOB_KEY: ('waiting on data', WAITING_FOR_BASELINE, 900.),
                  other.key: ('waiting on data', '', 901.)}
        with patch.object(work, 'baseline_ready', return_value=False) as ready:
            self.assertEqual(work._remaining([parent, v4, other], states)[JOB_KEY], 900.)
            ready.return_value = True
            self.assertEqual(work._remaining([parent, v4, other], states), {JOB_KEY: 0., other.key: 901.})
            states[JOB_KEY] = ('paused', WAITING_FOR_BASELINE, 900.)
            self.assertEqual(work._remaining([parent, v4, other], states)[JOB_KEY], 900.)

    def test_values_hold_blocks_v4_and_priority_independently_of_focus_and_pause(self):
        from src.proj import PATH

        root = self.root / 'financial_version_replays' / 'v4'
        snapshot = self.root / 'financial_version_snapshots' / 'v4'
        root.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        (snapshot / 'snapshot-id').touch()
        for name in ('comparison.json', 'hold-after-values.json', 'focus-v4', PRIORITY_REQUEST):
            (root / name).touch()
        identity, revision = JOB_KEY.split('/')
        v4 = work.Job(identity, revision, '')
        other = work.Job('ht_master_backfill', 'v1', '')
        dependent = work.Job('dependent', 'v1', '', (identity,))
        with patch.object(PATH, 'lc_machine', self.root):
            self.assertFalse(priority_requested(self.root))
            jobs = [v4, other, dependent]
            self.assertEqual(work._remaining(jobs, {}), {job.key: float('inf') for job in jobs})
            (root / 'focus-v4').unlink()
            self.assertEqual(work._remaining(jobs, {}), {
                JOB_KEY: float('inf'), other.key: 0., dependent.key: float('inf')})
            (root / 'hold-after-values.json').unlink()
            self.assertTrue(priority_requested(self.root))

    def test_v4_focus_keeps_other_work_parked_during_review_until_completion(self):
        from src.proj import PATH

        root = self.root / 'financial_version_replays' / 'v4'
        root.mkdir(parents=True)
        (root / 'focus-v4').touch()
        (root / 'paused.json').touch()
        parent = work.Job('financial_versions', 'v1', '')
        identity, revision = JOB_KEY.split('/')
        v4 = work.Job(identity, revision, '', (parent.identity,))
        other = work.Job('ht_master_backfill', 'v1', '')
        states = {v4.key: ('paused', 'review', 900.)}
        jobs = [parent, v4, other]
        with patch.object(PATH, 'lc_machine', self.root), patch.object(work, 'baseline_ready', return_value=True):
            self.assertEqual(work._remaining(jobs, states)[parent.key], 0.)
            states[parent.key] = ('complete', '', 0.)
            self.assertEqual(work._remaining(jobs, states), {JOB_KEY: 900., other.key: float('inf')})
            (root / 'paused.json').rename(root / 'previous-pause.json')
            self.assertEqual(work._remaining(jobs, states), {JOB_KEY: 0., other.key: float('inf')})
            (root / 'computed.json').touch()
            self.assertEqual(work._remaining(jobs, states)[other.key], 0.)

    def test_explicit_v4_request_hands_off_huatai_lease_at_checkpoint(self):
        from src.proj import PATH

        run = self.root / 'financial_version_replays' / 'v4'
        snapshot = self.root / 'financial_version_snapshots' / 'v4'
        run.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        (run / 'comparison.json').touch()
        (snapshot / 'snapshot-id').touch()
        worker = control.Checkpoint()
        with (patch.object(PATH, 'lc_machine', self.root), patch.object(control, '_system_request', return_value=None),
              patch.object(control, '_yield_reason', return_value=None), patch.object(worker, '_publish')):
            try:
                worker(task='ht_master_backfill', item='201301')
                self.assertTrue(worker.acquired)
                (run / PRIORITY_REQUEST).touch()
                worker.last_probe = 0.
                with self.assertRaisesRegex(control.MaintenanceYield, 'safe checkpoint'):
                    worker(item='201302')
                self.assertFalse(worker.acquired)
                worker(task='financial_history_replay', item='inventory')
                self.assertTrue(worker.acquired)
                (run / 'computed.json').touch()
                self.assertFalse(priority_requested(self.root))
            finally:
                worker.close()

    def test_running_worker_parks_for_priority_and_resumes_same_execution(self):
        requested, entered, release, published = Event(), Event(), Event(), Event()

        def priority():
            requested.set()
            with control.priority_scope('daily_update'):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError('Priority work never released')

        def checkpoint():
            # Disable probe throttling after deliberately advancing to a new safe unit.
            worker.last_probe = 0
            worker(item='20261203')
            return os.getpid()

        write_pulse = control._pulse

        def pulse(state):
            write_pulse(state)
            if state['status'] == 'waiting':
                published.set()

        with (patch.object(control, '_pulse', side_effect=pulse),
              patch.object(control, 'enabled', return_value=True),
              patch.object(control, '_system_request', return_value=None),
              patch.object(control, '_yield_reason', side_effect=lambda: 'daily_update'
                           if requested.is_set() and not release.is_set() else None),
              patch.dict(os.environ, LEARNDL_MANAGED_RUN='fixture'),
              ThreadPoolExecutor(2) as pool):
            worker = control.checkpoint()
            worker(task='holding', stage='values')
            control.show_progress(worker, 'factor_values', 12, 20, 'factor_dates',
                                  last_completed='holding_top_addnum/20261202')
            try:
                priority_run = pool.submit(priority)
                self.assertTrue(requested.wait(3))
                parked = pool.submit(checkpoint)
                self.assertTrue(entered.wait(3))
                self.assertTrue(published.wait(3))
                self.assertFalse(parked.done())
                self.assertEqual(control.read('checkpoint-fixture')['status'], 'waiting')
                row = control.read('checkpoint-fixture')
                self.assertEqual(row['work_progress']['done'], 12)
                self.assertEqual(row['work_progress']['last_completed'], 'holding_top_addnum/20261202')
                release.set()
                self.assertEqual(parked.result(timeout=5), os.getpid())
                self.assertIsNone(priority_run.result(timeout=5))
                self.assertEqual(control.read('checkpoint-fixture')['status'], 'running')
            finally:
                release.set()
                worker.close()

    def test_checkpoint_logs_progress_without_counting_uncommitted_current_item(self):
        from src.proj import Logger

        with (patch.object(control, '_system_request', return_value=None),
              patch.object(control, '_yield_reason', return_value=None),
              patch.object(control.time, 'monotonic', return_value=1000) as now,
              patch.object(Logger, 'info') as info,
              patch.dict(os.environ, LEARNDL_MANAGED_RUN='fixture')):
            worker = control.checkpoint()
            try:
                worker(task='formula', stage='values')
                control.show_progress(worker, 'factor_values', 8, 20, 'factor_dates', last_completed='factor/20261202')
                now.return_value += 3
                worker(item='factor/20261203')
                row = control.read(control.TASK)
                self.assertEqual(row['checkpoint_count'], 2)
                self.assertEqual(row['item'], 'factor/20261203')
                self.assertEqual(row['work_progress']['done'], 8)
                self.assertEqual(info.call_count, 1)
                now.return_value += 60
                worker(item='factor/20261204')
                self.assertIn('8/20 factor_dates', info.call_args.args[0])
                self.assertIn('last recorded factor/20261202', info.call_args.args[0])
                worker(stage='statistics', item='')
                self.assertIsNone(control.read(control.TASK)['work_progress'])
            finally:
                worker.close()

    def test_system_request_aborts_even_while_parked(self):
        with (patch.object(control, '_yield_reason', return_value='weekly_update'),
              patch.object(control, '_system_request', side_effect=[None, None, 'patch maintenance']),
              patch.object(control.time, 'sleep'),
              patch.dict(os.environ, LEARNDL_MANAGED_RUN='fixture')):
            worker = control.checkpoint()
            with self.assertRaisesRegex(control.MaintenanceYield, 'patch maintenance'):
                worker()
            self.assertEqual(control.read('checkpoint-fixture')['status'], 'waiting')
            self.assertFalse(worker.acquired)

    def test_patch_upgrade_and_installation_still_request_a_checkpoint_exit(self):
        from src.ops.scheduling import channels, install_request, priority
        from src.ops.scheduling.autofix_store import Store, initialize
        from src.ops.scheduling.training_maintenance import publish_request

        directory = self.root.resolve() / 'control'
        initialize(directory, self.root / 'checkout')
        store = Store(directory)
        channels.initialize(store)
        priority.initialize(store)
        with (patch('src.ops.scheduling.autofix_store.state_dir', return_value=directory),
              patch.object(install_request, 'current', return_value={}) as installation):
            channels.reserve(store, 'git', channels.GROUPS)
            self.assertEqual(control._system_request(), 'Git update')
            channels.reserve(store, 'git', channels.GROUPS, version_upgrade=True)
            self.assertEqual(control._system_request(), 'Git update')
            channels.reserve(store, 'git', channels.GROUPS, version_upgrade=False)
            self.assertIsNone(control._system_request())
            publish_request('patch', '0.7.30', directory=self.root, interval=60)
            self.assertEqual(control._system_request(), 'patch maintenance')
            installation.return_value = {'phase': 'draining'}
            self.assertEqual(control._system_request(), 'watchdog installation')

    def test_start_timeout_and_parked_heartbeat_quarantine(self):
        run = dict(id='a', task=control.TASK, maintenance_head='old', checkpoint_started=20)
        with patch.object(control.time, 'monotonic', return_value=920):
            self.assertTrue(control.expired_checkpoint(run))
            with patch.dict(os.environ, LEARNDL_MANAGED_RUN='a'):
                control._pulse({'status': 'waiting', 'task': 'holding', 'stage': 'values'})
            self.assertFalse(control.expired_checkpoint(run))
        with patch.object(control.time, 'monotonic', return_value=1820):
            self.assertTrue(control.expired_checkpoint(run))
            control.record_timeout(run)
        self.assertEqual(control.read('quarantine')['head'], 'old')
        self.assertEqual(control.read(control.TASK)['stage'], 'values')

    def test_live_worker_activity_keeps_the_last_safe_checkpoint(self):
        run = dict(id='a', task=control.TASK, maintenance_head='old', checkpoint_started=20)
        guard = control.checkpoint()
        guard.position.update(task='holding', stage='values', checkpoint_at=100, checkpoint_count=1)
        active = control.ReplayWorker(pid=123, phase='calculating', date=20261203, factor='lncap')
        event = control.ReplayEvent(pid=123, level='warning', message='fixture warning', date=20261203, factor='lncap')
        with (patch.dict(os.environ, LEARNDL_MANAGED_RUN='a'),
              patch.object(control.time, 'monotonic', return_value=20) as clock):
            control._pulse(guard.position)
            before = control.read('checkpoint-a')
            clock.return_value += control.LIMIT
            guard.parallel_observation([active], [event])
            self.assertEqual(control.read('checkpoint-a'), before)
            self.assertTrue(control.expired_checkpoint(run))
            control.record_timeout(run)
        stopped = control.snapshot(self.root)[control.TASK]
        self.assertEqual(stopped['checkpoint_at'], 100)
        self.assertEqual(stopped['factor_replay_activity']['events'], [event])
        control.report(control.TASK, task='holding', stage='values', factor_replay_activity={'run': 'new'})
        self.assertEqual(control.timeout_checkpoint('a'), before)

    def test_idle_archive_is_once_and_new_revision_executes(self):
        channel = control.TASK
        first = work.Job('holding', 'v1', '')
        execute = Mock(return_value=('complete', 'changed=12'))
        for _ in range(3):
            work.run_work(channel, [first], execute, Mock())
        execute.assert_called_once_with(first)
        second = work.Job('holding', 'v2', '')
        work.run_work(channel, [second], execute, Mock())
        self.assertEqual(execute.call_count, 2)
        with closing(work._db()) as db:
            self.assertEqual(db.execute('SELECT status,smtp FROM notices').fetchall(),
                             [('complete', 1), ('complete', 1)])
        self.assertEqual(control.read(channel)['status'], 'idle')

    def test_blocked_dependencies_allow_independent_holding_repair(self):
        jobs = [work.Job('minutes', 'v1', ''), work.Job('formulas', 'v1', '', ('minutes',)),
                work.Job('holding', 'v1', '')]
        execute = Mock(side_effect=[('waiting on data', 'missing inputs'), ('complete', 'changed=12')])
        for _ in range(2):
            work.run_work(control.TASK, jobs, execute, Mock())
        self.assertEqual([call.args[0].identity for call in execute.call_args_list], ['minutes', 'holding'])
        self.assertEqual(control.read(control.TASK)['status'], 'pending')

    def test_failing_job_retries_independently_and_does_not_block_holding(self):
        first = work.Job('minutes', 'v1', '')
        next_job = work.Job('holding', 'v1', '')
        execute = Mock(side_effect=[ValueError('bad inputs'), ('complete', 'changed=12')])
        with self.assertRaisesRegex(RuntimeError, 'minutes: bad inputs'):
            work.run_work(control.TASK, [first, next_job], execute, Mock())
        self.assertEqual([call.args[0] for call in execute.call_args_list], [first, next_job])
        with closing(work._db()) as db:
            states = work._states(db, control.TASK)
        self.assertEqual(states[first.key][0], 'error')
        self.assertEqual(states[next_job.key][0], 'complete')

    def test_fixed_datablock_reuses_shards_and_keeps_live_dates_on_both_sides(self):
        import sqlite3
        from types import SimpleNamespace

        import numpy as np
        import torch

        from src.ops.maintenance_stages import rebuild_data_block
        from src.ops.nightly_factor_repair import Repair
        from src.data.preprocess import nightly_rebuild as rebuild
        from src.data.util import DataBlock
        from src.proj import Save
        from src.proj.db.io.mmap import ArrayMemoryMap

        writing = False

        @contextmanager
        def writer(*args):
            nonlocal writing
            writing = True
            try:
                yield
            finally:
                writing = False

        def checkpoint():
            self.assertFalse(writing)

        target = self.root / 'X_holding.mmap'
        days = [20251031, 20251103, 20251104, 20251105]
        index = {'date': np.array(days), 'secid': np.array([1]), 'feature': np.array(['holding'])}
        Save.mmap(torch.tensor([1., 2., 3., 4.]).reshape(1, 4, 1, 1), target, index=index)
        processor = SimpleNamespace(load_start=days[0], load_end=days[-1], pre_process=Mock(
            return_value=DataBlock(torch.tensor([20.]).reshape(1, 1, 1, 1), np.array([1]),
                                   np.array([days[1]]), np.array(['holding']))))
        with (closing(sqlite3.connect(':memory:')) as db,
              patch.object(rebuild.PrePros, 'get_processor', return_value=processor),
              patch.object(DataBlock, 'path_preprocess', return_value=target),
              patch.object(DataBlock, 'preprocess_lock', side_effect=writer),
              patch.object(DataBlock, 'preprocess_dates', return_value=index['date']),
              patch.object(rebuild, 'Dates', return_value=[days[1]])):
            guard = Mock(side_effect=checkpoint)
            job = Repair(db, guard, 0)
            publish = ArrayMemoryMap._publish

            def interrupt(live, staging, *, preserved=None):
                if live != target:
                    return publish(live, staging, preserved=preserved)
                live.rename(live.with_name(live.name + '.old'))
                raise RuntimeError('interrupted between renames')

            with patch.object(ArrayMemoryMap, '_publish', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    rebuild_data_block(job, 'test', 'predict', 'holding', repair_bounds=(days[1], days[1]))
            self.assertFalse(target.exists())
            self.assertTrue(rebuild_data_block(job, 'test', 'predict', 'holding', repair_bounds=(days[1], days[1])))
            self.assertTrue(rebuild_data_block(job, 'test', 'predict', 'holding', repair_bounds=(days[1], days[1])))
        guard.assert_called()
        processor.pre_process.assert_called_once_with(days[1], days[1])
        result = ArrayMemoryMap.load(target, index=True)
        self.assertEqual(result['index']['date'].tolist(), days)
        self.assertEqual(result['values'].flatten().tolist(), [1., 20., 3., 4.])

    def test_scoped_block_retries_missing_dates_and_recopies_after_daily_replacement(self):
        import sqlite3
        from types import SimpleNamespace

        import numpy as np
        import torch

        from src.ops.nightly_factor_repair import Repair
        from src.data.preprocess import nightly_rebuild as rebuild
        from src.data.util import DataBlock
        from src.proj import Save
        from src.proj.db.io.mmap import ArrayMemoryMap

        days = np.array([20251031, 20251103, 20251104, 20251105])
        index = dict(date=days, secid=np.array([1]), feature=np.array(['holding']))
        target = self.root / 'X_holding.mmap'

        def daily(values):
            Save.mmap(torch.tensor(values).reshape(1, len(days), 1, 1), target, index=index)

        def block(values):
            return DataBlock(torch.tensor(values).reshape(1, len(values), 1, 1),
                             index['secid'], days[1:1 + len(values)], index['feature'])

        daily([1., 2., 3., 4.])
        processor = SimpleNamespace(load_start=days[0], load_end=days[-1],
                                    pre_process=Mock(side_effect=[block([20.]), block([20., 30.])]))
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        job = Repair(db, Mock(), 0, revision='subset', scoped=True)
        with (patch.object(rebuild.PrePros, 'get_processor', return_value=processor),
              patch.object(DataBlock, 'path_preprocess', return_value=target),
              patch.object(rebuild, 'Dates', return_value=days[1:3])):
            def attempt():
                return rebuild.rebuild_block(job, 'subset', 'predict', 'holding',
                                             repair_bounds=(int(days[1]), int(days[2])))

            self.assertFalse(attempt())
            self.assertIsNone(job.read('subset_block', 'predict/holding/202511-20251103-20251104'))
            publish = ArrayMemoryMap._publish

            def interrupt(live, staging, *, preserved=None):
                if live == target:
                    raise RuntimeError('interrupted before publication')
                publish(live, staging, preserved=preserved)

            with patch.object(ArrayMemoryMap, '_publish', side_effect=interrupt), self.assertRaisesRegex(RuntimeError, 'interrupted'):
                attempt()
            daily([9., 2., 3., 4.])
            self.assertTrue(attempt())
            self.assertTrue(attempt())
        self.assertEqual(processor.pre_process.call_count, 2)
        result = ArrayMemoryMap.load(target, index=True)
        self.assertEqual(result['index']['date'].tolist(), days.tolist())
        self.assertEqual(result['values'].flatten().tolist(), [9., 20., 30., 4.])

    def test_holding_repair_reuses_published_values_and_refreshes_only_changed_stats(self):
        import sqlite3
        from contextlib import nullcontext

        import pandas as pd

        from src.ops import nightly_factor_repair
        from src.ops.maintenance_jobs import holding
        from src.proj import Dates

        name = 'holding_top_addnum'
        days = [20251201, 20251202, 20251203, 20251204]
        targets = {day: self.root / f'{day}.feather' for day in days}
        factor = Mock(db_src='factor', db_key=name)
        factor.target_dates.return_value = Dates(days)
        factor.stored_dates.return_value = Dates(days[:2])
        factor.stats_target_dates.return_value = {'daily': Dates(days[:3]), 'weekly': Dates(days[:2])}
        factor.target_path.side_effect = targets.__getitem__
        factor.load_factor.side_effect = lambda day: pd.read_feather(targets[day])
        factor.validate_value.side_effect = lambda frame, day, strict: frame

        def values(day):
            if day == days[3]:
                raise FileNotFoundError('source disclosure missing')
            return pd.DataFrame({'secid': [1], name: [.8 if day == days[1] else .4]})

        factor.side_effect = values
        for day in days[:2]:
            pd.DataFrame({'secid': [1], name: [.4]}).to_feather(targets[day])
        descriptor = Mock()
        descriptor.path_exact.side_effect = targets.__getitem__
        db_file = self.root / 'holding.sqlite'
        with (patch.object(holding.holding, '__all__', [name]),
              patch.object(holding.FactorCalculator, 'get', return_value=factor),
              patch.object(holding, 'factor_family', return_value=Mock(context=Mock(return_value=nullcontext()))),
              patch.object(holding.CALENDAR, 'updated', return_value=days[-1]),
              patch.object(holding.DataBlock, 'path_preprocess', return_value=self.root),
              patch.object(holding, 'rebuild_block', return_value=True) as rebuild,
              patch.object(nightly_factor_repair, 'DBPath', return_value=descriptor)):
            guard = Mock()
            with closing(sqlite3.connect(db_file)) as db:
                repair = nightly_factor_repair.Repair(db, guard, 0, revision=holding.REVISION)
                self.assertEqual(holding._execute(repair, guard)[0], 'waiting on data')
            self.assertEqual(factor.call_count, 4)
            rebuild.assert_not_called()
            factor.side_effect = lambda day: pd.DataFrame({'secid': [1], name: [.6]})
            with closing(sqlite3.connect(db_file)) as db:
                repair = nightly_factor_repair.Repair(db, guard, 0, revision=holding.REVISION)
                self.assertEqual(holding._execute(repair, guard), ('complete', 'checked=1, changed=1, filled=2'))
                self.assertIn('previously published', holding._execute(repair, guard)[1])
            self.assertEqual(factor.call_count, 5)
            self.assertEqual([call.args for call in factor.update_periodic_stats.call_args_list],
                             [('daily', days[1:3]), ('weekly', [days[1]])])
            self.assertEqual([call.args[2:4] for call in rebuild.call_args_list],
                             [('fit', 'holding'), ('predict', 'holding')])
            backup = self.root / f'.{holding.REVISION}_backup' / targets[days[1]].name
            self.assertEqual(pd.read_feather(backup)[name].tolist(), [.4])
