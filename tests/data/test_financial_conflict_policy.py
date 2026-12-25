"""Verify the capital, bank, shadow and notification boundaries of PIT conflict review."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader.financial_review import review_disclosure, shadow_earnings_pair
from src.ops import maintenance_work as work
from src.ops.maintenance_logs import conflict_summary

__all__ = []


class ConflictPolicyTest(unittest.TestCase):
    def setUp(self):
        self.annual = pd.DataFrame(dict(secid=920985, ts_code=['920985.BJ', '835985.BJ'],
                                        ann_date=20250401, end_date=20241231, update_flag='1',
                                        invest_capital=[80., 120.], interestdebt=30.))
        self.bal = pd.DataFrame(dict(secid=920985, ts_code='920985.BJ', ann_date=20250401,
                                     f_ann_date=[20250401, 20251225], update_flag=1,
                                     report_type='1', comp_type='1', end_date=20241231,
                                     total_assets=[100., 140.], total_liab=50.,
                                     total_hldr_eqy_inc_min_int=[50., 90.]))
        self.quarter = self.annual.assign(ann_date=20250410, end_date=20250331,
                                          roic=[10., 8.], ebit=10., invest_capital=80.)
        self.income = self.bal.iloc[:1].assign(ann_date=20250410, f_ann_date=20250410, end_date=20250331,
                                               total_profit=50., income_tax=10.)
        self.addCleanup(fin._last_candidates.cache_clear)

    def test_visible_capital_and_change_of_opening_in_same_quarter(self):
        def load(p, *args, **kwargs):
            return self.annual if p == 20241231 else self.quarter

        def many(periods, *args, **kwargs):
            return load(periods[0]).set_index('end_date')

        with (patch.object(fin.INDI, 'get', side_effect=load), patch.object(fin.INDI, 'gets', side_effect=many),
              patch.object(fin.BS, 'get', side_effect=lambda p, *_: self.bal if p == 20241231 else pd.DataFrame()),
              patch.object(fin.IS, 'get', return_value=self.income) as income):
            def value(day):
                return fin._select_pit_rows(self.annual, 'invest_capital', day, 'indicator').iloc[0, 0]

            self.assertEqual(value(20250401), 80.)
            self.assertEqual(value(20251225), 120.)
            with fin.prior_financial_selection(), patch.object(fin.Logger, 'warning') as warning:
                self.assertTrue(pd.isna(value(20251225)))
                warning.assert_not_called()
            with fin.frozen_financial_replay():
                self.assertTrue(pd.isna(value(20251225)))
            record = review_disclosure('indicator', 'roic', 920985, 20250331, 20250410)
            snapshots = record['pit']
            assert isinstance(snapshots, dict)
            self.assertEqual(snapshots['20251224']['values']['roic'], 10.)
            self.assertEqual(snapshots['20251225']['values']['roic'], 8.)
            income.return_value = pd.concat([self.income, self.income.assign(
                ann_date=20251001, f_ann_date=20251001, income_tax=20.)])
            self.assertTrue(fin._select_pit_rows(self.quarter, 'roic', 20251001, 'indicator').roic.isna().all())
            self.quarter = self.quarter.assign(ebit=[10., 12.])
            self.assertTrue(fin._select_pit_rows(self.quarter, 'roic', 20250410, 'indicator').roic.isna().all())

    def test_mixed_ebit_preserves_only_a_previously_unique_ratio_on_the_verified_row(self):
        annual = self.annual.assign(invest_capital=80.)
        current = self.quarter.assign(invest_capital=[80., 120.], ebit=[10., 12.], roic=[10., 11.])
        balance = self.bal.assign(ann_date=20250410, f_ann_date=[20250410, 20251225], end_date=20250331)
        with (patch.object(fin.INDI, 'gets', side_effect=lambda dates, *a, **kw:
                           (annual if dates == [20241231] else current).set_index('end_date')),
              patch.object(fin.BS, 'get', return_value=balance),
              patch.object(fin.IS, 'get', return_value=self.income)):
            def value(day):
                return fin._select_pit_rows(current, 'roic', day, 'indicator').roic.iloc[0]

            self.assertEqual(value(20250410), 10.)
            self.assertTrue(pd.isna(value(20251225)))
            current = current.assign(roic=[10., 9.6])
            self.assertTrue(pd.isna(value(20250410)))

    def test_no_imputation_or_fallback_to_earlier_balance(self):
        cases = [
            (self.annual, self.bal.assign(total_assets=100.)),
            (self.annual, self.bal.assign(ann_date=[20250401, 20250501])),
            (self.annual, self.bal.assign(comp_type='2')),
            (self.annual, pd.concat([self.bal, self.bal.iloc[[1]].assign(total_assets=130.)])),
            (self.annual.assign(interestdebt=[30., 31.]), self.bal),
            (self.annual.assign(invest_capital=[np.nan, 120.]), self.bal),
            (self.annual.assign(invest_capital=[81., 119.]), self.bal),
        ]
        for rows, balance in cases:
            with patch.object(fin.BS, 'get', return_value=balance):
                result = fin._select_pit_rows(rows, 'invest_capital', 20251225, 'indicator')
                self.assertTrue(result.invest_capital.isna().all())
                self.assertIn((920985, 20241231), result.attrs[fin._PIT_BLOCKED])

    def test_historical_bank_needs_both_proofs_and_shadow_never_changes_selection(self):
        rows = self.bal.assign(secid=601528, ts_code='601528.SH', comp_type='2',
                               ann_date=[20190301, 20190501], f_ann_date=20190501, end_date=20181231,
                               total_revenue=60., operate_profit=30., total_profit=20., n_income=10.,
                               other_bus_cost=1., assets_impair_loss=5., ebit=[32., 36.], ebitda=[42., 46.])
        cash = rows.iloc[:1].assign(depr_fa_coga_dpba=6., amort_intang_assets=3., lt_amort_deferred_exp=1.)

        def select(frame):
            return fin._select_pit_rows(frame.assign(ann_date=20190501), 'ebit', 20190501, 'income').ebit.iloc[0]

        with patch.object(fin.CF, 'get', return_value=cash):
            self.assertEqual(select(rows), 36.)
            with fin.prior_financial_selection():
                self.assertTrue(np.isnan(select(rows)))
            self.assertTrue(np.isnan(select(rows.assign(assets_impair_loss=4.))))
        with patch.object(fin.CF, 'get', return_value=cash.assign(amort_intang_assets=np.nan)):
            self.assertTrue(np.isnan(select(rows)))
        rows = rows.assign(comp_type='1', secid=300853, ts_code='300853.SZ')
        cash = cash.assign(comp_type='1', secid=300853, ts_code='300853.SZ')
        args = (rows, cash, 300853, 20181231, 20190501)
        self.assertEqual(shadow_earnings_pair(rows.iloc[[1]], *args), (36., 46.))
        self.assertIsNone(shadow_earnings_pair(rows.iloc[[0]], *args))
        self.assertIsNone(shadow_earnings_pair(rows, *args))
        with patch.object(fin.CF, 'get', return_value=cash):
            self.assertTrue(np.isnan(select(rows)))

    def test_grouping_keeps_reversions_and_new_factor_impacts(self):
        with (tempfile.TemporaryDirectory() as root, patch.object(work, 'runtime_dir', return_value=Path(root)),
              closing(work._db()) as db, patch.object(fin.Logger, 'warning') as warning):
            path = Path(root) / 'notice.log'
            with fin.financial_conflict_context('a'):
                for value in ('1', '1', '2', '1'):
                    fin._warn_pit_conflict('income', 'ebit', 123, 20181231, 20190501, (value, 'null'))
                fin._warn_pit_conflict('income', 'ebitda', 123, 20181231, 20190501, ('1', 'null'))
            self.assertEqual(warning.call_count, 4)
            lines = [call.args[0] for call in warning.call_args_list]
            path.write_text('\n'.join(lines))
            self.assertIn('candidate changes=1, filings=1', conflict_summary(path, db=db))
            path.write_text(lines[0])
            self.assertIn('Repeated PIT', conflict_summary(path, db=db))
            path.write_text(lines[0].replace('factor=a', 'factor=b'))
            self.assertIn('Financial PIT conflicts', conflict_summary(path, db=db))
            path.write_text(lines[1])
            self.assertIn('Financial PIT conflicts', conflict_summary(path, db=db))
