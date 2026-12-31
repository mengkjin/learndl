"""Factor plans and worker receipts preserve exact output coverage."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.proj import Base, Dates
from src.res.factor.calculator.factor_calc import FactorCalculator, StockFactorCalculator
from src.res.factor.calculator.update_jobs import (
    BaseUpdateJobList, JobResultEntry, UpdateJobAll, UpdateJobStats, _job_from_spec,
)
from src.res.factor.calculator.updater import FactorStatsUpdater, MarketFactorUpdater

__all__ = []


class FactorJobContractTest(TestCase):
    def test_worker_executes_frozen_all_dates_and_reports_missing_publication(self):
        calc = Mock()
        calc.factor_name = 'fixture'
        calc.level = 'level0'
        calc.target_dates.return_value = Dates([20240102, 20240103])
        job = UpdateJobAll(cast(FactorCalculator, calc), 20240102, 20240104)
        calc.target_dates.return_value = Dates([20240104])
        calc.update_planned_factors.return_value = False

        with patch.object(FactorCalculator, 'get', return_value=calc):
            rebuilt = _job_from_spec(job.to_spec())
        rebuilt.go()
        calc.update_planned_factors.assert_called_once()
        args, kwargs = calc.update_planned_factors.call_args
        self.assertEqual(list(args[0]), [20240102, 20240103])
        self.assertEqual(kwargs, {'start': 20240102, 'end': 20240104, 'overwrite': False})
        self.assertIn('targets=2, dates=20240102..20240103, search=20240102..20240104', repr(rebuilt))
        self.assertFalse(rebuilt.done)

    def test_stage_logs_the_collected_days_and_each_statistics_maturity_cutoff(self):
        calc = Mock(factor_name='fixture', level='level0')
        calc.target_dates.return_value = Dates([20240102, 20240109])
        calc.stats_target_dates.return_value = {
            'daily': Dates([20240102, 20240108]), 'weekly': Dates([20240101, 20240102]),
        }
        cases = (
            (MarketFactorUpdater, 1, {'values': {'cutoff': 20240109, 'current': 1, 'earlier': 1,
                                                 'dates': {'20240102': 1, '20240109': 1}}}),
            (FactorStatsUpdater, 2, {'daily': {'cutoff': 20240108, 'current': 1, 'earlier': 1,
                                              'dates': {'20240102': 1, '20240108': 1}},
                                     'weekly': {'cutoff': 20240102, 'current': 1, 'earlier': 1,
                                                'dates': {'20240101': 1, '20240102': 1}}}),
        )
        for updater, count, expected in cases:
            worker = updater()
            with (self.subTest(updater=updater.__name__),
                  patch.object(worker, 'calculators', return_value=[calc]),
                  patch.object(worker, 'logger') as logger,
                  patch.object(worker, 'process_collected_jobs', return_value=Base.UpdateFlag.SUCCESS),
                  patch('src.res.factor.calculator.updater.CALENDAR.updated', return_value=np.int64(20240109)),
                  patch('src.res.factor.calculator.updater.stats_mature_dates',
                        return_value={'daily': 20240108, 'weekly': 20240102})):
                self.assertEqual(worker.process_jobs(start=20240101), Base.UpdateFlag.SUCCESS)
                plan, timings = [entry.args[0] for entry in logger.stdout.call_args_list]
                self.assertIn(f'search=20240101..20240109 | jobs={count}', plan)
                self.assertEqual(json.loads(plan.split('targets=')[1]), expected)
                self.assertIn('discovery_s=', timings)
                self.assertIn('processing_s=', timings)
                self.assertIn('status=success', timings)

    def test_stage_logs_discovery_failure_without_starting_processing(self):
        worker = MarketFactorUpdater()
        with (patch.object(worker, 'collect_jobs', side_effect=OSError('unreadable partition')),
              patch.object(worker, 'process_collected_jobs') as process,
              patch.object(worker, 'logger') as logger):
            with self.assertRaisesRegex(OSError, 'unreadable partition'):
                worker.process_jobs(start=20240101, end=20240109)
            process.assert_not_called()
            timings = logger.stdout.call_args.args[0]
            self.assertIn('discovery_s=', timings)
            self.assertIn('processing_s=0.00 | status=error', timings)

    def test_stats_job_does_not_claim_completion_for_a_missing_planned_date(self):
        calc = Mock()
        calc.factor_name = 'fixture'
        calc.level = 'level0'
        calc.stats_stored_dates.return_value = {'daily': Dates([20240102])}
        job = UpdateJobStats(cast(FactorCalculator, calc), 'daily', 2024, np.array([20240102, 20240103]))
        job.go()
        self.assertFalse(job.done)
        self.assertFalse(calc.update_periodic_stats.call_args.kwargs.get('require_complete', False))
        calc.update_periodic_stats.side_effect = OSError('simulated write failure')
        job.go()
        self.assertFalse(job.done)

    def test_stats_overwrite_counts_fresh_rows_instead_of_preexisting_coverage(self):
        calc = Mock(factor_name='fixture', level='level0')
        dates = np.array([20240102, 20240103])
        calc.stats_stored_dates.return_value = {'daily': Dates(dates)}
        calc.update_periodic_stats.return_value = Dates([20240102])
        job = UpdateJobStats(cast(FactorCalculator, calc), 'daily', 2024, dates, overwrite=True)
        job.go()
        self.assertFalse(job.done)
        calc.stats_stored_dates.assert_not_called()
        calc.update_periodic_stats.return_value = Dates(dates)
        job.go()
        self.assertTrue(job.done)

    def test_stats_publication_allows_ordinary_partial_output_and_checks_rollback(self):
        calc = Mock(factor_name='fixture', db_key='fixture', indent=0, vb_level='never')
        calc.Factor.return_value.daily_stats.side_effect = lambda: pd.DataFrame({
            'date': [20240102], 'coverage': [0.5],
        })
        dates = Dates([20240102, 20240103])
        db = SimpleNamespace(path=Mock(), load=Mock(return_value=pd.DataFrame()), save=Mock(return_value=True))
        with (patch('src.res.factor.calculator.publication.DB', new=db),
              patch('src.res.factor.calculator.publication.output_lock', return_value=nullcontext())):
            written = FactorCalculator.update_periodic_stats(
                cast(FactorCalculator, calc), 'daily', dates, overwrite=True,
            )
            self.assertEqual(list(written), [20240102])
            saved = db.save.call_args.args[0]
            self.assertEqual(list(saved['date']), [20240102])
            self.assertIn('grouping_version', saved)
            db.save.reset_mock()
            with self.assertRaisesRegex(ValueError, '20240103'):
                FactorCalculator.update_periodic_stats(
                    cast(FactorCalculator, calc), 'daily', dates, overwrite=True, require_complete=True,
                )
            db.save.assert_not_called()

    def test_worker_receipt_is_validated_before_changing_any_job(self):
        calc = Mock()
        calc.factor_name = 'fixture'
        calc.level = 'level0'
        item = UpdateJobAll(cast(FactorCalculator, calc), dates=Dates([20240102]))
        chunk = BaseUpdateJobList('fixture', [item])
        report = chunk.build_report([], 0)
        entry = report['results'][0]
        accepted: JobResultEntry = entry.copy()
        accepted['done'] = True
        report['results'] = [accepted, entry]
        report['ok'] = 1
        report['total'] = 2
        with self.assertRaisesRegex(ValueError, 'does not match the factor plan'):
            chunk.apply_report(report)
        self.assertFalse(item.done)

    def test_invalid_cross_section_cannot_replace_a_published_factor(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'factor.feather'
            path.write_bytes(b'trusted')
            calc = Mock()
            calc.factor_name = 'fixture'
            calc.db_src = 'stock_factor'
            calc.db_key = 'fixture'
            calc.return_value = pd.DataFrame({'secid': [1, 1], 'fixture': [2., 3.]})
            with (patch('src.res.factor.calculator.publication.DB', new=SimpleNamespace(path=Mock(return_value=path),
                                                                                       save=Mock()))):
                with self.assertRaisesRegex(ValueError, 'Incomplete cross-section'):
                    StockFactorCalculator.calc_and_deploy(cast(StockFactorCalculator, calc), 20240102, overwrite=True)
            self.assertEqual(path.read_bytes(), b'trusted')
