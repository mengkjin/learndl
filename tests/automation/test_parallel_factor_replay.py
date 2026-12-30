"""Exercise dated scheduling, timing isolation and safe parallel replay recovery."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
from subprocess import Popen
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import pandas as pd
import portalocker

from src.data.loader import DATAVENDOR
from src.ops import factor_replay
from src.ops.factor_replay_worker import ReplayIdentity, Value
from src.ops.maintenance_jobs import financial_archive
from src.ops.maintenance_logs import conflict_summary, mirror_console
from src.ops.maintenance_work import _continuous
from src.ops.scheduling import data_maintenance
from src.ops.scheduling.data_maintenance import Checkpoint, MaintenanceYield
from src.ops.tasks.readonly_sqlite import read_rows
from src.res.factor.calculator.factor_families import factor_family
from src.res.factor.calculator.family_timings import FamilyTimings, TimingKey, TimingSample

__all__ = []


class DatePartitionTest(TestCase):
    @skipUnless(os.name == 'posix', 'Parallel replay requires POSIX')
    def test_financial_override_follows_only_the_admitted_job_revision(self):
        guard = Checkpoint()
        guard.acquired = True
        job = next(j for j in _continuous() if j.identity == 'financial_history_replay')
        self.assertEqual(job.revision, 'financial_history_replay_v4')
        reports = Mock(job=job)
        guard.stage_reports = reports
        guard.position.update(task=job.identity, stage='values')
        with (patch.dict(os.environ, LEARNDL_MANAGED_RUN='test'),
              patch.object(os, 'sched_getaffinity', return_value=set(range(16)), create=True),
              patch.object(factor_replay, 'available_bytes', return_value=32 << 30),
              patch.object(factor_replay, '_training_active', return_value=True)):
            self.assertEqual(factor_replay.worker_limit(guard, 'financial', 200), 4)
            self.assertEqual(factor_replay.worker_limit(guard, 'financial', 3), 3)
            settings = factor_replay._settings(guard)
            self.assertEqual(factor_replay._memory_budget([], 'financial', settings, 10 << 30)[1], 2)
            for retired in ('financial_history_replay_v1', 'financial_history_replay_v2'):
                reports.job = job._replace(revision=retired)
                self.assertEqual(factor_replay.worker_limit(guard, 'financial', 200), 1)
            reports.job = job
            guard.position['task'] = 'other'
            self.assertEqual(factor_replay.worker_limit(guard, 'financial', 200), 1)
            guard.stage_reports = None
            self.assertEqual(factor_replay.worker_limit(guard, 'formula', 200), 1)
            guard.factor_replay_job = job.key
            self.assertEqual(factor_replay.worker_limit(guard, 'financial', 200), 4)

    def test_admission_rejects_drift_or_unverified_checkout(self):
        with (patch.dict(os.environ, LEARNDL_MANAGED_RUN='test'),
              patch('src.ops.scheduling.run_store.RunStore') as store,
              patch.object(factor_replay, 'replay_identity') as identity):
            store.return_value.get.return_value = dict(maintenance_head='old', launch=dict(commit='old', dirty=False))
            for commit, dirty in (('new', False), ('old', True), ('old', None)):
                identity.return_value = ReplayIdentity(commit, dirty, 'inputs')
                with self.assertRaises(MaintenanceYield):
                    factor_replay._admitted_identity('financial')
            identity.return_value = ReplayIdentity('old', False, 'inputs')
            self.assertEqual(factor_replay._admitted_identity('financial'), identity.return_value)

    def test_idle_training_and_first_day_memory_limits(self):
        gib = 1 << 30
        with (patch('src.ops.scheduling.run_store.RunStore') as store,
              patch.object(factor_replay.os, 'sched_getaffinity', create=True, return_value=set(range(32))),
              patch.object(factor_replay, 'available_bytes', return_value=64 * gib) as available):
            store.return_value.active.return_value = [dict(owner='idle_worklist', phase='running')]
            self.assertEqual(factor_replay._limit('financial', {}, 2 * gib), 2)
            store.return_value.active.return_value = []
            self.assertEqual(factor_replay._limit('financial', {}, 2 * gib), 4)
            available.return_value = gib
            workers = [Mock(peak=0, resident=Mock(return_value=6 * gib)) for _ in range(2)]
            self.assertEqual(factor_replay._memory_budget(workers, 'financial', {}, 2 * gib), (6 * gib, 1))

    def test_contiguous_partition_minimizes_the_maximum(self):
        for costs in ((1, 2, 2, 5, 8, 2, 1), (8, 1, 1, 1, 1, 1, 8), (1, 1, 1, 1, 1, 1, 1)):
            weights = {20240102 + 2 * index: cost for index, cost in enumerate(costs)}
            for workers in range(1, len(weights) + 1):
                ranges = factor_replay.partition_dates(weights, workers)
                self.assertEqual(len(ranges), workers)
                self.assertEqual([day for dates in ranges for day in dates], list(weights))
                maximum = max(sum(weights[day] for day in dates) for dates in ranges)
                expected = min(max(sum(costs[a:b]) for a, b in zip((0, *cuts), (*cuts, len(costs)), strict=True))
                               for cuts in combinations(range(1, len(costs)), workers - 1))
                self.assertEqual(maximum, expected)

    def test_replay_samples_are_scoped_and_weight_only_pending_factors(self):
        with TemporaryDirectory() as folder:
            history = FamilyTimings(Path(folder) / 'timings.sqlite')
            name = 'lncap'
            family = factor_family(name)
            key = TimingKey.for_family('level0', 'process', family, (name,))
            history.record([TimingSample(key, 20., 1)])
            history.record_replay('financial', [('family', TimingSample(key, float(i), i)) for i in range(1, 8)])
            self.assertEqual(history.estimates('level0', 'process', set())[0][(family.fingerprint, (name,))], 20.)
            self.assertEqual(history.replay_estimates('holding'), {})
            weights, coverage = factor_replay._Weights(history, 'financial', {20240102: [name]}).values(
                {20240102: [name]})
            self.assertEqual(weights, {20240102: 5.})
            self.assertEqual(coverage, 1.)


@skipUnless(os.name == 'posix', 'Replay subprocess needs POSIX descriptor inheritance')
class ParallelReplayTest(TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        # As in run_full, the coordinator initializes the shared WAL before spawning.
        self.archive = folder / 'conflicts.sqlite'
        self.enterContext(patch.object(financial_archive, 'journal_path', return_value=self.archive))
        self.enterContext(financial_archive.replay_conflict_archive())
        self.history = FamilyTimings(folder / 'timings.sqlite')
        self.enterContext(patch.object(factor_replay, 'FamilyTimings', return_value=self.history))
        self.enterContext(patch.object(factor_replay, '_settings', return_value={}))
        self.enterContext(patch.object(factor_replay, '_limit', return_value=2))
        self.enterContext(patch.object(DATAVENDOR, 'clear_all'))
        self.guard = Checkpoint()
        self.guard.gate = portalocker.Lock(folder / 'compute.lock')
        self.guard.gate.acquire()
        self.guard.acquired = True
        self.guard.position.update(task='test', stage='values')
        self.addCleanup(self.guard.close)
        self.enterContext(patch.object(self.guard, '_publish'))
        self.report = self.enterContext(patch.object(data_maintenance, 'report'))
        self.procs = []
        self.drain = self.enterContext(patch.object(self.guard, 'parallel_drain_requested', return_value=False))
        self.resume = self.enterContext(patch.object(self.guard, 'parallel_resume'))
        self.fail_on_calculation = False
        self.slow_calculation = False

        def start_with_fixture(command, **kwargs):
            if list(command[1:3]) != ['-u', '-c']:
                return Popen(command, **kwargs)
            code = ('import tests.automation.test_parallel_factor_replay as fixture; '
                    f'fixture._synthetic_worker({self.fail_on_calculation!r}, {self.slow_calculation!r}, {str(folder)!r})')
            child = Popen([*command[:3], code, *command[4:]], **kwargs)
            self.procs.append(child)
            return child

        self.enterContext(patch.object(factor_replay.subprocess, 'Popen', side_effect=start_with_fixture))

    def test_four_ranges_keep_their_conflict_context_in_one_journal(self):
        days = (20240102, 20240103, 20240104, 20240105)
        with patch.object(factor_replay, '_limit', return_value=4):
            factor_replay.parallel_values(self.guard, 'financial', {day: ('liab_equ',) for day in days},
                                          4, lambda _: True)
        self.assertEqual(len(self.procs), 4)
        records = [json.loads(body) for body, in read_rows(self.archive, 'SELECT body FROM events', [], strict=True)]
        self.assertEqual({e['identity']['inputs'] for e in records}, {factor_replay.replay_identity('formula').inputs})
        self.assertCountEqual([(e['factor'], e['factor_day']) for e in records], [('liab_equ', d) for d in days])
        self.assertTrue(all(e['asof'] == 20231020 and len(e['rows']) == 2 for e in records))

    def test_mismatched_worker_inputs_exit_before_publication(self):
        previous = factor_replay.replay_identity('financial')
        with (patch.object(factor_replay, '_admitted_identity',
                           return_value=ReplayIdentity(previous.commit, previous.dirty, 'stale')),
              self.assertRaisesRegex(MaintenanceYield, 'launch changed')):
            factor_replay.parallel_values(self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)},
                                          2, self.fail_publish)
        self.assertTrue(all(child.poll() is not None for child in self.procs))

    def test_slow_panel_parks_between_snapshots_without_publishing_partial_values(self):
        self.slow_calculation = True
        published: list[int] = []
        parked: list[tuple[int, ...]] = []
        boundary = self.guard.parallel_boundary

        def checkpoint(summary):
            parked.append(tuple(published))
            boundary(summary)

        def publish(value: Value):
            published.append(value.day)
            return True

        with (patch.object(factor_replay, '_FINANCIAL_BARRIER_SECONDS', .6),
              patch.object(factor_replay, '_BUDGET_SECONDS', .15),
              patch.object(self.guard, 'parallel_boundary', side_effect=checkpoint)):
            factor_replay.parallel_values(self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)},
                                          2, publish)
        self.assertIn((20240103,), parked)
        self.assertEqual(published, [20240103, 20240102])
        self.assertEqual(parked[-1], tuple(published))

    def test_warning_is_visible_before_publication(self):
        output: list[str] = []

        def publish(value: Value):
            if value.day == 20240102:
                self.assertIn('Financial PIT conflict income/revenue', ''.join(output))
            return True

        with mirror_console(output.append):
            factor_replay.parallel_values(self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)},
                                          2, publish)

    def test_upgrade_during_panel_keeps_partial_factor_pending(self):
        self.slow_calculation = True
        self.resume.side_effect = MaintenanceYield('Git update')
        published: list[int] = []

        def publish(value: Value):
            self.drain.return_value = True
            published.append(value.day)
            return True

        with self.assertRaises(MaintenanceYield):
            factor_replay.parallel_values(self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)},
                                          2, publish)
        self.assertEqual(published, [20240103])
        self.assertTrue(all(child.poll() == 0 for child in self.procs))

    def test_drain_restarts_and_preserves_published_values(self):
        days = (20240102, 20240103, 20240104, 20240105)
        inventory = {day: ('lncap', 'btop') for day in days}
        receipts = Counter({(days[0], 'lncap'): 1})

        def publish(value: Value) -> bool:
            assert value.frame is not None
            self.assertEqual(value.frame[value.name].tolist(), [float(value.day)])
            receipts[value.day, value.name] += 1
            if sum(receipts.values()) == 2:
                self.drain.return_value = True
                sleep(.55)
            return True

        def resume():
            self.assertTrue(all(child.poll() is not None for child in self.procs))
            self.drain.return_value = False

        self.resume.side_effect = resume
        pending = {day: tuple(name for name in names if (day, name) not in receipts) for day, names in inventory.items()}
        factor_replay.parallel_values(self.guard, 'financial', pending, 2, publish)
        self.assertEqual(receipts, Counter((day, name) for day, names in inventory.items() for name in names))
        self.resume.assert_called_once()
        self.assertTrue(all(child.poll() == 0 for child in self.procs))
        self.assertTrue(self.history.replay_estimates('test/values/financial/process/1'))

    def test_upgrade_leaves_unpublished_values_pending_and_joins_children(self):
        self.drain.return_value = True
        self.resume.side_effect = MaintenanceYield('Git update')
        with self.assertRaises(MaintenanceYield):
            factor_replay.parallel_values(self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)}, 2,
                                          lambda value: self.fail_publish(value))
        self.assertTrue(all(child.poll() == 0 for child in self.procs))
        self.resume.assert_called_once()

    def test_child_failure_joins_siblings(self):
        self.fail_on_calculation = True
        output: list[str] = []
        with mirror_console(output.append):
            with self.assertRaisesRegex(RuntimeError, r'worker .* exited at lncap/20240102: RuntimeError: simulated'):
                factor_replay.parallel_values(
                    self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)}, 2, lambda _: True,
                )
        self.assertTrue(all(child.poll() is not None for child in self.procs))
        self.assertIn('Traceback (most recent call last)', ''.join(output))
        self.assertRegex(''.join(output), r'\[replay worker \d+\] RuntimeError: simulated worker calculation failure')
        activity = self.report.call_args.kwargs['factor_replay_activity']
        failure = next(event for event in activity['events'] if event['level'] == 'error')
        self.assertEqual((failure['date'], failure['factor']), (20240102, 'lncap'))
        self.assertEqual(activity['workers'], [])

    def test_worker_warning_survives_in_progress_and_financial_segment(self):
        self.slow_calculation = True
        output: list[str] = []
        with mirror_console(output.append):
            factor_replay.parallel_values(
                self.guard, 'financial', {20240102: ('lncap',), 20240103: ('lncap',)}, 2, lambda _: True,
            )
        text = ''.join(output)
        alert = 'Financial PIT conflict income/revenue secid=1 end=20230930 ann=20231020 candidates=(1, 2)'
        self.assertIn(alert, text)
        matching = [event for event in self.report.call_args.kwargs['factor_replay_activity']['events']
                    if event['message'] == alert]
        self.assertEqual(len(matching), 1)
        event = matching[0]
        self.assertEqual(event['level'], 'warning')
        self.assertIn(event['pid'], {child.pid for child in self.procs})
        self.assertTrue(any(event['message'] == 'fixture input caution' and event['level'] == 'warning'
                            for event in self.report.call_args.kwargs['factor_replay_activity']['events']))
        self.assertTrue(any(
            worker['pid'] == event['pid'] and worker['phase'] == 'calculating'
            and worker['date'] == 20240102 and worker['factor'] == 'lncap'
            for call in self.report.call_args_list for worker in call.kwargs['factor_replay_activity']['workers']
        ))
        with TemporaryDirectory() as folder:
            segment = Path(folder) / 'segment.log'
            segment.write_text(text, encoding='utf-8')
            self.assertIn('distinct=1', conflict_summary(segment))

    def fail_publish(self, value: Value) -> bool:
        self.fail(f'Published during drain: {value.name}/{value.day}')


def _synthetic_worker(fail: bool, slow: bool, folder: str) -> None:
    import sys

    from src.data.loader import financial_data
    from src.ops.factor_replay_worker import run_worker
    from src.proj import Logger
    from src.res.factor.calculator import FactorCalculator
    from src.res.factor.calculator.factor_calc import _require_existing_inputs

    class Factor:
        level = 'level0'

        def __init__(self, name: str):
            self.factor_name = name

        def __call__(self, day: int) -> pd.DataFrame:
            if not _require_existing_inputs.get():
                raise AssertionError('Replay worker can publish upstream inputs')
            if fail and day == 20240102:
                raise RuntimeError('simulated worker calculation failure')
            if self.factor_name == 'liab_equ':
                rows = pd.DataFrame(dict(secid=42, ann_date=20231020, end_date=20230930,
                                         update_flag=1, revenue=[100., 99.]))
                financial_data._select_pit_rows(rows, 'revenue', 20231020, 'income')
            if day == 20240102 and self.factor_name == 'lncap':
                Logger.warning('Financial PIT conflict income/revenue secid=1 end=20230930 ann=20231020 candidates=(1, 2)')
                Logger.alert1('fixture input caution')
                if slow:
                    cache = financial_data._observation_cache.get()
                    assert cache is not None
                    for cutoff in (20231020, 20231021, 20231020):
                        cache[0]('sales@ttm', 'diff', cutoff)
            return pd.DataFrame({'secid': [1], self.factor_name: [float(day)]})

        def validate_value(self, frame: pd.DataFrame, day: int, *, strict: bool) -> pd.DataFrame:
            if not strict:
                raise AssertionError(f'Expected strict validation for {day}')
            return frame

    from src.ops import factor_replay_worker
    capture = factor_replay_worker.replay_identity

    def after_import(profile):
        if not FactorCalculator.definition_imported:
            raise AssertionError('Worker identified before importing factor definitions')
        return capture(profile)

    def snapshot(expression, method, cutoff):
        sleep(1.3)
        return pd.Series([cutoff])

    with (patch.object(financial_archive, 'journal_path', return_value=Path(folder) / 'conflicts.sqlite'),
          patch.object(financial_data, '_latest_observation', side_effect=snapshot),
          patch.object(FactorCalculator, 'get', side_effect=Factor),
          patch.object(factor_replay_worker, 'replay_identity', side_effect=after_import)):
        run_worker(int(sys.argv[1]), 'financial', int(sys.argv[3]))
