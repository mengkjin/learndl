"""Check stock family placement, timing history and execution boundaries."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.data import DATAVENDOR
from src.proj.util.functional.parallel import parallel, serial_execution
from src.res.factor.calculator import updater as updater_module
from src.res.factor.calculator import factor_families as registry
from src.res.factor.calculator import update_jobs
from src.res.factor.calculator.factor_calc import FactorCalculator
from src.res.factor.calculator.factor_families import FactorFamily, factor_family
from src.res.factor.calculator.family_timings import FamilyTimings, TimingKey, TimingSample
from src.res.factor.calculator.update_jobs import BaseUpdateJob, BaseUpdateJobList, UpdateJobDate
from src.res.factor.defs.stock.level0.highfreq.hf_correlation import inday_mkt_beta
from src.res.factor.defs.stock.level1.behavior._umr_inputs import UMR_FAMILY
from src.res.factor.defs.stock.level1.behavior.momentum_umr_raw import umr_raw_1m, umr_raw_3m

DAY = 20250421
LEVEL = 'level1'


def _job(name: str, day: int = DAY, *, succeeds: bool = True) -> UpdateJobDate:
    return UpdateJobDate(Mock(level=LEVEL, factor_name=name,
                              update_day_factor=Mock(return_value=succeeds)), day)


def _sample(family: FactorFamily, seconds: float, stamp: int = 1, *, members: tuple[str, ...] | None = None):
    return TimingSample(TimingKey.for_family(LEVEL, 'process', family, members or family.members), seconds, stamp)


class FamilyTimingsTest(TestCase):
    def test_factor_moves_from_singleton_into_validated_family(self):
        previous = factor_family('example_a')
        self.assertEqual(previous.members, ('example_a',))
        with patch.dict(registry._families, clear=True), patch.dict(registry._by_member, clear=True):
            family = registry.register_factor_family(FactorFamily('example', ('example_b', 'example_a')))
            self.assertIs(factor_family('example_a'), family)
            self.assertNotEqual(previous.fingerprint, family.fingerprint)
            with self.assertRaisesRegex(ValueError, 'membership.*example_a'):
                registry.register_factor_family(FactorFamily('overlap', ('example_a',)))
            with self.assertRaisesRegex(ValueError, 'Unknown.*example_b'):
                registry.validate_factor_families({'example_a': umr_raw_1m})
            calculators: dict[str, type[FactorCalculator]] = {'example_a': umr_raw_1m, 'example_b': inday_mkt_beta}
            with self.assertRaisesRegex(ValueError, 'one level.*example_b'):
                registry.validate_factor_families(calculators)
            calculators['example_b'] = umr_raw_3m
            registry.validate_factor_families(calculators)

    def test_prune_each_definition_subset_and_mode_separately(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        history = FamilyTimings(temp / 'timings.sqlite3')
        singleton = factor_family('ordinary')
        subset = UMR_FAMILY.members[:1]
        version = FactorFamily(UMR_FAMILY.name, UMR_FAMILY.members, timing_version=2)
        changed = FactorFamily(UMR_FAMILY.name, UMR_FAMILY.members[:-1])
        self.assertNotEqual(changed.fingerprint, UMR_FAMILY.fingerprint)
        # An older report returned late must not evict a more recent execution.
        history.record([_sample(UMR_FAMILY, stamp, stamp) for stamp in (8, 7, 6, 5, 4, 3, 2, 1)])
        history.record([
            _sample(UMR_FAMILY, 90, 0),
            _sample(UMR_FAMILY, 2, members=subset),
            _sample(version, 40),
            _sample(singleton, 4),
            TimingSample(TimingKey.for_family(LEVEL, 'serial', singleton, singleton.members), 11, 1),
        ])

        estimates, fallback = history.estimates(LEVEL, 'process', {singleton.fingerprint})
        self.assertEqual(estimates[(UMR_FAMILY.fingerprint, tuple(sorted(UMR_FAMILY.members)))], 6)
        self.assertEqual(estimates[(UMR_FAMILY.fingerprint, subset)], 2)
        self.assertEqual(estimates[(version.fingerprint, tuple(sorted(version.members)))], 40)
        self.assertNotIn((changed.fingerprint, tuple(sorted(changed.members))), estimates)
        self.assertEqual(fallback, 4)
        self.assertEqual(history.estimates(LEVEL, 'serial', {singleton.fingerprint})[1], 11)
        self.assertEqual(history.estimates(LEVEL, 'process', set())[1], 1)


class FamilyPlacementTest(TestCase):
    def setUp(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        self.history = FamilyTimings(temp / 'timings.sqlite3')
        self.enterContext(patch.object(updater_module, 'FamilyTimings', return_value=self.history))
        self.enterContext(patch.object(updater_module, 'MAX_PROCESS_NUM', 2))
        self.enterContext(patch.object(updater_module, 'MIN_PROCESS_NUM', 2))
        self.updater = updater_module.StockFactorUpdater()
        self.enterContext(patch.object(self.updater, 'groups_multiprocessing', True))
        self.enterContext(patch.object(self.updater, 'jobs_multithreading', False))

    def test_single_date_balances_whole_families_using_samples(self):
        ordinary = [('heavy', 9), ('medium', 2), ('light', 1)]
        self.history.record([_sample(UMR_FAMILY, 10), *(_sample(factor_family(n), t) for n, t in ordinary)])
        jobs: list[BaseUpdateJob] = [_job(name) for name in [*UMR_FAMILY.members, *(n for n, _ in ordinary)]]
        grouped = self.updater.grouped_jobs(LEVEL, BaseUpdateJobList('jobs', jobs))
        chunks = list(grouped.values())
        self.assertEqual([chunk.estimated_seconds for chunk in chunks], [11, 11])
        self.assertEqual({job.factor_name for job in chunks[0]}, {*UMR_FAMILY.members, 'light'})
        self.assertEqual({job.factor_name for job in chunks[1]}, {'heavy', 'medium'})
        self.assertCountEqual([job for chunk in chunks for job in chunk], jobs)

    def test_multiple_dates_keep_every_date_on_one_worker(self):
        self.history.record([_sample(factor_family(n), t) for n, t in [('heavy', 8), ('medium', 5), ('light', 3)]])
        jobs: list[BaseUpdateJob] = [
            _job('heavy', DAY), _job('light', DAY), _job('medium', DAY + 1),
            _job('medium', DAY + 2), _job('light', DAY + 2),
        ]
        chunks = list(self.updater.grouped_jobs(LEVEL, BaseUpdateJobList('jobs', jobs)).values())
        self.assertEqual([chunk.estimated_seconds for chunk in chunks], [11, 13])
        self.assertEqual(set(chunks[0]), {jobs[0], jobs[1]})
        self.assertEqual(set(chunks[1]), set(jobs[2:]))

    def test_one_family_runs_locally_and_records_serial_sample(self):
        jobs: list[BaseUpdateJob] = [_job(name) for name in UMR_FAMILY.members[:2]]
        batch = BaseUpdateJobList('jobs', jobs)
        with (patch.object(DATAVENDOR, 'data_storage_control'),
              patch.object(updater_module, 'parallel', side_effect=AssertionError('unexpected process pool'))):
            self.updater.process_level_jobs(LEVEL, batch)
        self.assertTrue(all(job.done for job in batch))
        estimates, _ = self.history.estimates(LEVEL, 'serial', set())
        self.assertIn((UMR_FAMILY.fingerprint, tuple(sorted(UMR_FAMILY.members[:2]))), estimates)
        self.assertFalse(self.history.estimates(LEVEL, 'process', set())[0])

    def test_forced_serial_execution_uses_one_chunk(self):
        jobs: list[BaseUpdateJob] = [_job('one', DAY), _job('two', DAY + 1)]
        with serial_execution():
            chunks = self.updater.grouped_jobs(LEVEL, BaseUpdateJobList('jobs', jobs))
        self.assertEqual(len(chunks), 1)
        self.assertCountEqual(next(iter(chunks.values())), jobs)

    def test_thread_pool_receives_longest_families_first(self):
        calls: list[str] = []
        jobs: list[BaseUpdateJob] = [_job(name) for name in ('a_short', 'z_long')]
        for job, seconds in zip(jobs, (1, 9), strict=True):
            family = factor_family(job.factor_name)
            key = TimingKey.for_family(LEVEL, 'thread', family, family.members)
            self.history.record([TimingSample(key, seconds, 1)])

        def update(name):
            calls.append(name)
            return True

        def execute_in_submission_order(tasks, **kwargs):
            self.assertTrue(kwargs.pop('method'))
            return parallel(tasks, method=False, **kwargs)

        with (patch.object(self.updater, 'groups_multiprocessing', False),
              patch.object(self.updater, 'jobs_multithreading', True),
              patch.object(DATAVENDOR, 'data_storage_control'),
              patch.object(update_jobs, 'parallel', side_effect=execute_in_submission_order),
              patch.object(jobs[0].calc, 'update_day_factor', side_effect=lambda *a, **kw: update('a_short')),
              patch.object(jobs[1].calc, 'update_day_factor', side_effect=lambda *a, **kw: update('z_long'))):
            self.updater.process_level_jobs(LEVEL, BaseUpdateJobList('jobs', jobs))
        self.assertEqual(calls, ['z_long', 'a_short'])

    def test_deadline_stops_between_family_members_and_discards_the_attempt(self):
        jobs: list[BaseUpdateJob] = [_job(name) for name in UMR_FAMILY.members[:2]]
        first, second = jobs
        now = 0.0

        def exceed_deadline(*args, **kwargs):
            nonlocal now
            now = 2
            return True

        with (patch.object(first.calc, 'update_day_factor', side_effect=exceed_deadline),
              patch.object(DATAVENDOR, 'data_storage_control'),
              patch.object(update_jobs, 'monotonic', lambda: now)):
            report = BaseUpdateJobList('jobs', jobs).process(deadline=1)
        self.assertTrue(first.done)
        self.assertFalse(second.done)
        self.assertEqual(report['timings'], [])
