"""Check replay caches against the scalar selector and the original rolling panels."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader import financial_pit as pit
from src.data.loader import pit_windows as windows
from src.data.loader.financial_supplements import FinancialSupplements
from src.data.loader.financial_versions import FinancialVersions
from src.proj import PATH
from src.res.factor.defs.stock.level0.fundamental import valuation_static as valuation
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM

__all__ = []


class WindowTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / 'versions.feather'
        source = PATH.resource / 'default_data/supplement/financial/versions.feather'
        FinancialVersions(source).records.head(0).to_feather(path)
        aliases = root / 'aliases.csv'
        aliases.write_text('old_code,new_code,list_date,source\n833819,920819,20240424,verified\n')
        supplements = FinancialSupplements(root, {}, issuers=aliases)
        self.view = pit.FinancialPIT(FinancialVersions(path), supplements)
        self.rows: dict[tuple[str, int], pd.DataFrame] = {}
        self.enterContext(patch.object(pit, '_read', side_effect=lambda t, p: self.rows.get((t, p), pd.DataFrame())))
        self.enterContext(patch.object(fin, '_reviewed_pit', return_value=self.view))

    def add(self, table: str, period: int, code: int, day: int, amount: float, **extra):
        row = dict(secid=code, end_date=period, ann_date=day, f_ann_date=day, ts_code=str(code),
                   update_flag=1, comp_type='1', report_type='1', revenue=amount,
                   total_hldr_eqy_exc_min_int=amount, n_cashflow_act=amount,
                   total_profit=amount, fin_exp_int_exp=2., income_tax=1., c_pay_acq_const_fiolta=3.)
        row.update(extra)
        self.rows[table, period] = pd.concat([self.rows.get((table, period), pd.DataFrame()),
                                             pd.DataFrame([row])], ignore_index=True)

    def test_calendar_revision_and_unobserved_intervals(self):
        for table in ('income', 'balance', 'cashflow'):
            for code in (1, 2, 833819):
                for i, period in enumerate((20221231, 20230331, 20230630, 20230930, 20231231)):
                    self.add(table, period, code, period, (i + 1) * 31.)
            self.add(table, 20231231, 1, 20240421, 165., **{REPLACED_FROM: 20240427})
            self.add(table, 20240331, 2, 20240422, 33.)
            self.add(table, 20240331, 1, 20240426, 38., **{AVAILABLE_FROM: 20240429})
            self.add(table, 20240331, 2, 20240426, np.nan)
        self.rows['express', 20240331] = pd.DataFrame([dict(secid=2, ann_date=20240422, **{AVAILABLE_FROM: 20240423})])
        self.rows['disclosure', 20240331] = pd.DataFrame([dict(secid=2, actual_date=20240422, **{AVAILABLE_FROM: 20240425})])
        dates = pd.Index([20240329, 20240331, *range(20240420, 20240431), 20240630])
        def panels():
            return [fin.FinData.latest_panel(expr, dates, absent=0.) for expr in (
                'equ@qtr', 'sales@qtr', 'sales@ttm', 'ncfo@qtr', 'fcfe@ttm')]
        tick = Mock()
        with fin.financial_observation_cache():
            expected = panels()
            before = pit._SELECTED.get()
            with windows.replay_windows(tick):
                actual = panels()
                count = tick.call_count
                self.assertGreater(count, 0)
                panels()
                self.assertEqual(tick.call_count, count)
            self.assertIs(pit._SELECTED.get(), before)
        for baseline, result in zip(expected, actual, strict=True):
            pd.testing.assert_frame_equal(baseline, result, check_exact=True, check_column_type=False)
        self.assertEqual(actual[0].loc[20240423, 833819], 155.)
        self.assertEqual(actual[0].loc[20240424, 920819], 155.)
        self.assertTrue(pd.isna(actual[0].loc[20240426, 2]))

    def test_conflict_still_reaches_scalar_archive_and_template_is_separate(self):
        for value in (12., 13.):
            self.add('income', 20231231, 1, 20240401, value)
        self.add('income', 20231231, 2, 20240401, 50., comp_type='7')
        with fin.financial_observation_cache(), windows.replay_windows(lambda: None):
            for general in (False, True):
                selected, conflicts = self.view.statement('income', 20231231, 20240402, general_only=general)
                self.assertEqual(conflicts.secid.tolist(), [1, 1])
                self.assertEqual((2, 20231231) in selected.index, not general)
                self.assertTrue(selected.at[(1, 20231231), '_whole_blocked'])

    def test_denominators_are_scoped_by_date_frequency_and_worker(self):
        data = pd.DataFrame({1: [11.]}, index=[20240422])
        with (patch.object(valuation, 'get_denominator_hist', return_value=data) as denominator,
              patch.object(fin.FinData, 'latest_panel', return_value=data)):
            for _ in range(2):
                with valuation._replay_valuation_cache():
                    for field in ('ebit@ttm', 'ncfo@qtr'):
                        valuation._valuation_panel(field, 'ev', 20240422, 1, 1)
                    valuation._valuation_panel('equ@qtr', 'mv', 20240422, 1, 1)
                    valuation._valuation_panel('equ@qtr', 'mv', 20240422, 3, 21)
                    valuation._valuation_panel('equ@qtr', 'mv', 20240423, 1, 1)
            self.assertEqual(denominator.call_count, 8)

    def test_checkpoint_restores_original_cache_on_yield(self):
        self.add('balance', 20231231, 1, 20240401, 23.)
        with fin.financial_observation_cache():
            previous = fin._observation_cache.get()
            selector = pit._SELECTED.get()
            with self.assertRaises(InterruptedError), windows.replay_windows(Mock(side_effect=InterruptedError)):
                self.view.statement('balance', 20231231, 20240401)
            self.assertIs(previous, fin._observation_cache.get())
            self.assertIs(selector, pit._SELECTED.get())
