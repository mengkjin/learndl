"""Historical financial repair dependency and restart coverage."""
from __future__ import annotations

from contextlib import closing
import sqlite3
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.automation.maintenance_jobs import financial_pit as job
from src.proj import Dates

__all__ = ['FinancialPITMaintenanceTest']


class FinancialPITMaintenanceTest(unittest.TestCase):
    def test_repair_uses_next_session_and_only_affected_risk_windows(self):
        first, regression, later, outside = 20250829, 20250901, 20261207, 20281207
        frame = pd.DataFrame({'secid': [1], 'leverage': [0.]})
        factor = Mock()
        factor.db_src, factor.db_key = 'stock_factor', 'example'
        factor.stored_dates.return_value = Dates(first)
        factor.stats_stored_dates.return_value = {'daily': Dates(first), 'weekly': Dates()}
        factor.validate_value.return_value = frame
        model = Mock()
        model.calc_leverage.return_value = pd.Series([1.], index=[1])
        model.calc_model.return_value = (frame, frame)
        model.calc_common_risk.return_value = frame
        model.calc_specific_risk.return_value = frame
        stored = {'exp': [first], 'coef': [first, regression], 'res': [first, regression],
                  'cov': [first, regression, later, outside], 'spec': [first, regression, later, outside]}

        def dates(_src, key):
            return Dates(stored[key.removeprefix('tushare_cne5_')])

        def window(day, size, _kind):
            self.assertEqual(size, 504)
            return [regression] if day in (regression, later) else [outside]

        observations = pd.DataFrame({name: [1.] for name in job._FIELDS},
                                    index=pd.MultiIndex.from_tuples([(920985, 20250630)]))
        with (closing(sqlite3.connect(':memory:')) as ledger,
              patch.object(job.INDI, 'acc', return_value=observations),
              patch.object(job, '_last_exposure_date', return_value=first) as freeze,
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job.TuShareCNE5_Calculator, '__new__', return_value=model),
              patch.object(job.DataBlock, 'path_preprocess') as path,
              patch.object(job.DB, 'dates', side_effect=dates),
              patch.object(job.DB, 'load', return_value=frame),
              patch.object(job.CALENDAR, 'trailing', side_effect=window),
              patch.object(job, '_publish') as publish):
            path.return_value.exists.return_value = False
            publish.side_effect = [None] * 3 + [RuntimeError('write interrupted')]
            with self.assertRaisesRegex(RuntimeError, 'write interrupted'):
                job._execute(ledger, Mock(), 0)

            publish.reset_mock(side_effect=True)
            self.assertEqual(job._execute(ledger, Mock(), 0)[0], 'complete')
            self.assertEqual([(call.args[3], call.args[4]) for call in publish.call_args_list], [
                ('tushare_cne5_exp', first),
                ('tushare_cne5_coef', regression), ('tushare_cne5_res', regression),
                ('tushare_cne5_cov', regression), ('tushare_cne5_spec', regression),
                ('tushare_cne5_cov', later), ('tushare_cne5_spec', later),
            ])
            self.assertEqual(job._execute(ledger, Mock(), 0)[0], 'complete')
            self.assertEqual(publish.call_count, 7)
            freeze.assert_called_once()
