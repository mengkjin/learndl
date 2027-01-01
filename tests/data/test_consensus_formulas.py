"""Hand-calculated controls for annual, forward and revision consensus forecasts."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import call, patch

import numpy as np
import pandas as pd

from src.data.loader.analyst import ANALYST

__all__ = []


class ForwardTest(TestCase):
    def test_all_months_and_missing_years(self):
        current = pd.Series([12., -4., 0., np.nan, np.nan], index=[1, 2, 3, 5, 6], name='np')
        following = pd.Series([24., 12., 8., np.nan, 0.], index=[1, 3, 4, 5, 6], name='np')
        for month in range(1, 13):
            with self.subTest(month=month), patch.object(ANALYST, 'get_val_est', side_effect=[current, following]):
                result = ANALYST.get_val_ftm(20240015 + month * 100, 'np')
                np.testing.assert_allclose(result.sort_index(), [12 + month, -4, month, 8, np.nan, 0.])

    def test_lag_recomputes_both_years_and_month(self):
        with patch.object(ANALYST, 'get_val_est', side_effect=[pd.Series([-12.]), pd.Series([12.])]) as annual:
            result = ANALYST.get_val_ftm(20240131, 'eps', n_month=6, lag_month=3)
        self.assertEqual(annual.call_args_list, [call(20231102, 2023, 'eps', 6), call(20231102, 2024, 'eps', 6)])
        self.assertEqual(result.item(), 10.)

    def test_no_institutions_for_one_fiscal_year(self):
        row = pd.DataFrame(dict(secid=[1], org_name=['A'], report_date=[20240629], quarter=['2024Q4'], eps=[-2.]))
        with patch.object(ANALYST, 'get_report', side_effect=lambda d: row if d == 20240629 else row.iloc[:0]):
            self.assertEqual(ANALYST.get_val_ftm(20240629, 'eps', n_month=1).loc[1], -2.)
            row['quarter'] = '2023Q4'
            self.assertTrue(ANALYST.get_val_ftm(20240629, 'eps', n_month=1).empty)


class UnitsTest(TestCase):
    def test_money_converted_once_per_share_and_roe_untouched(self):
        from src.res.factor.defs.stock.level0.analyst import forecast

        latest = pd.DataFrame(dict(secid=[1], report_date=[20240422], op_rt=[100.], np=[-5.],
                                   op_pr=[0.], tp=[12.], eps=[-.5], roe=[12.5]))
        valuation = pd.DataFrame(dict(secid=[1], total_mv=[2_000_000.]))
        with (patch.object(ANALYST, 'get_trailing_reports', return_value=latest) as reports,
              patch.object(forecast.DATAVENDOR.TRADE, 'get_val', return_value=valuation) as market):
            cases: list[tuple[forecast.ValType, float]] = [
                ('sales', 1_000_000.), ('np', -50_000.), ('op', 0.), ('tp', 120_000.),
            ]
            for metric, yuan in cases:
                with self.subTest(metric=metric):
                    self.assertEqual(ANALYST.get_val_est(20240422, 2024, metric).item(), yuan)
                    ratio = forecast.valtop_estimate(20240522, 2024, metric, lag_month=1)
                    self.assertAlmostEqual(ratio.item(), yuan / 2_000_000.)
                    reports.assert_called_with(20240422, 12, latest=True, quarter='2024Q4')
                    market.assert_called_with(20240422)
            self.assertEqual(ANALYST.get_val_est(20240422, 2024, 'eps').item(), -.5)
            self.assertEqual(ANALYST.get_val_est(20240422, 2024, 'roe').item(), 12.5)


class WeightedTest(TestCase):
    def test_per_field_decay_missing_zero_and_negative(self):
        # 180 natural days from January 1 to June 29 in a leap year.
        rows = pd.DataFrame(dict(secid=[1, 1, 2, 2, 3, 4, 4], report_date=[20240101, 20240629] * 3 + [20240629],
                                 np=[9., np.nan, np.nan, np.nan, 0., 0., -4.], eps=[None, -3., 0., 3., 4., None, None]),
                            index=[3, 5, 9, 13, 14, 16, 17])
        original = rows.copy()
        np.testing.assert_allclose(ANALYST.weighted_val(rows, 20240629, 'np'), [9., np.nan, 0., -2.])
        np.testing.assert_allclose(ANALYST.weighted_val(rows, 20240629, 'eps'), [-3., 2., 4., np.nan])
        pd.testing.assert_frame_equal(rows, original)

    def test_zero_weight_and_indexed_revision_input(self):
        rows = pd.DataFrame(dict(secid=[1, 1, 2], org_name=['a', 'b', 'c'],
                                 report_date=[20200101, 20240629, 20240629], np=[5., np.nan, -1.]))
        rows = rows.set_index(['secid', 'org_name'])
        values = ANALYST.weighted_val(rows, 20240629, 'np', half_life=1)
        self.assertEqual(values.index.name, 'secid')
        np.testing.assert_allclose(values, [np.nan, -1.])

    def test_latest_field_same_day_order_boundaries_and_lag(self):
        # The latest A report has no EPS. Carry the earlier value but decay
        # with the latest report date. B contributes a real zero at half weight.
        rows = pd.DataFrame(dict(secid=1, quarter='2024Q4', org_name=['B', 'B', 'A', 'A', 'A', 'A', 'A'],
                                 report_date=[20231231, 20240101, 20240201, 20240201, 20240629, 20240629, 20240630],
                                 eps=[99., 0., 5., 9., np.nan, np.nan, 88.],
                                 np=[99., np.nan, 3., -3., 4., -6., 88.]))
        with patch.object(ANALYST, 'get_report', side_effect=lambda d: rows.loc[rows.report_date == d]):
            self.assertAlmostEqual(ANALYST.get_val_est(20240729, 2024, 'eps', 6, 1).item(), 6.)
            self.assertAlmostEqual(ANALYST.get_val_est(20240729, 2024, 'np', 6, 1).item(), -60_000.)

    def test_all_missing_annual_field_falls_back_before_blending(self):
        rows = pd.DataFrame(dict(secid=[1, 2, 3] * 2, org_name='A', quarter=['2024Q4'] * 3 + ['2025Q4'] * 3,
                                 report_date=20240629, eps=[np.nan, np.nan, 0., -2., np.nan, 8.]))
        with patch.object(ANALYST, 'get_report', side_effect=lambda d: rows if d == 20240629 else rows.iloc[:0]):
            np.testing.assert_allclose(ANALYST.get_val_ftm(20240629, 'eps', 1), [-2., np.nan, 4.])
