"""Factor plans and worker receipts preserve exact output coverage."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.proj import Dates
from src.res.factor.calculator.factor_calc import FactorCalculator, StockFactorCalculator
from src.res.factor.calculator.update_jobs import (
    BaseUpdateJobList, JobResultEntry, UpdateJobAll, UpdateJobStats, _job_from_spec,
)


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
        self.assertFalse(rebuilt.done)

    def test_stats_job_does_not_claim_completion_for_a_missing_planned_date(self):
        calc = Mock()
        calc.factor_name = 'fixture'
        calc.level = 'level0'
        calc.stats_stored_dates.return_value = {'daily': Dates([20240102])}
        job = UpdateJobStats(cast(FactorCalculator, calc), 'daily', 2024, np.array([20240102, 20240103]))
        job.go()
        self.assertFalse(job.done)
        self.assertTrue(calc.update_periodic_stats.call_args.kwargs['require_complete'])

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
            with (patch('src.res.factor.calculator.factor_calc.DB', new=SimpleNamespace(path=Mock(return_value=path),
                                                                                       save=Mock()))):
                with self.assertRaisesRegex(ValueError, 'Incomplete cross-section'):
                    StockFactorCalculator.calc_and_deploy(cast(StockFactorCalculator, calc), 20240102, overwrite=True)
            self.assertEqual(path.read_bytes(), b'trusted')
