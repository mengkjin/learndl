"""PIT histories estimate only isolated, knowable, non-disputed gaps."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import DATAVENDOR, financial_data as fin
from src.res.factor.defs.stock.level0.analyst import forecast, surprise
from src.res.factor.defs.stock.level0.behavior import momentum_pead

__all__ = ['FinancialHistoryGapsTest']


def _rows(periods, values, field='revenue', secid=1, *, announced=None, flag: int | list[int] = 1):
    return pd.DataFrame({
        'secid': secid, 'end_date': periods, 'f_ann_date': announced if announced is not None else periods,
        'update_flag': flag, field: values,
    }).set_index('end_date')


class FinancialHistoryGapsTest(unittest.TestCase):
    def setUp(self):
        # Use just the fixture securities plus the existing JSON reviews.
        self.enterContext(fin.financial_replay_v2_inputs())

    def test_only_estimate_after_right_anchor_and_replace_with_real_versions(self):
        raw = _rows([20240331, 20240630, 20240930, 20240630, 20240630],
                    [20., np.nan, 100., 62., 65.], announced=[20240401, 20240801, 20241001, 20241015, 20241101])
        with patch.object(fin.IS, 'gets', return_value=raw), fin.financial_observation_cache():
            self.assertTrue(pd.isna(fin.IS.acc_latest('revenue', 20240930).at[1]))
            for day, expected in [(20240930, np.nan), (20241001, 60.), (20241015, 62.), (20241101, 65.)]:
                with self.subTest(day=day):
                    acc = fin.IS.acc('revenue', day, 4, ffill=True)
                    np.testing.assert_allclose(acc.xs(20240630, level='end_date').revenue.to_numpy(), [expected])
                    self.assertEqual((1, 20240630) in acc.attrs.get(fin._ESTIMATED, ()), day == 20241001)
            self.assertEqual(fin.IS.qtr_latest('revenue', 20241001).at[1], 40.)
            self.assertEqual(fin.IS.qtr('revenue', 20241001).iloc[0, 0], 40.)
            self.assertEqual(fin.IS.qtr_latest('revenue', 20241015).at[1], 38.)

    def test_no_cross_security_extrapolation_or_filling_multi_quarter_gaps(self):
        periods = [20240331, 20240630, 20240930, 20241231]
        raw = pd.concat([
            _rows(periods, [10., np.nan, np.nan, 50.]),
            _rows(periods, [np.nan, 40., 80., np.nan], secid=2),
            _rows(periods, [30., 50., np.nan, 110.], secid=3),
        ])
        with patch.object(fin.IS, 'gets', return_value=raw):
            acc = fin.IS.acc('revenue', 20250101, 4, ffill=True)
            np.testing.assert_allclose(acc['revenue'], [10., np.nan, np.nan, 50., np.nan, 40., 80., np.nan,
                                                         30., 50., 80., 110.])
            self.assertEqual(acc.attrs[fin._ESTIMATED], {(3, 20240930)})

    def test_conflict_withdrawal_and_later_blank_are_protected(self):
        periods = [20240331, 20240630, 20240930, 20241231]
        raw = pd.concat([
            _rows(periods, [10., 20., 40., 50.]),
            _rows([20240630], [23.]),
            _rows(periods, [10., np.nan, 40., 50.], secid=2, flag=[1, 99, 1, 1]),
            _rows(periods, [10., 24., 40., 50.], secid=3),
            _rows([20240630], [np.nan], secid=3, announced=[20240901]),
        ])
        with patch.object(fin.IS, 'gets', return_value=raw):
            acc = fin.IS.acc('revenue', 20250101, 4, ffill=True)
            qtr = fin.IS.qtr('revenue', 20250101, 4, ffill=True)
            self.assertTrue(acc.xs(20240630, level='end_date').isna().all().all())
            self.assertTrue(qtr.xs(20240930, level='end_date').isna().all().all())
            self.assertFalse(acc.attrs.get(fin._ESTIMATED))

    def test_quarantined_date_cannot_become_an_interpolated_gap(self):
        raw = _rows([20240630, 20240930, 20241231, 20250331], [10., 20., 200., 30.], field='ocfps',
                    secid=920152, announced=[20240831, 20241031, 20250428, 20250420])
        with patch.object(fin.INDI, 'gets', return_value=raw.rename(columns={'f_ann_date': 'ann_date'})):
            # The reviewed 2024 annual filing excludes the vendor date of April 28.
            before = fin.INDI.acc('ocfps', 20250428, 4)
            after = fin.INDI.acc('ocfps', 20250429, 4)
            self.assertTrue(pd.isna(before.at[(920152, 20241231), 'ocfps']))
            self.assertEqual(after.at[(920152, 20241231), 'ocfps'], .1949)

    def test_cumulative_year_reset_and_no_chained_estimates(self):
        raw = pd.concat([
            _rows([20231231, 20240630, 20240930, 20250331, 20250630], [500., 80., 110., 50., 90.]),
            _rows([20240331, 20240930, 20250331], [20., 120., 60.], secid=2),
        ])
        with patch.object(fin.IS, 'gets', return_value=raw):
            acc = fin.IS.acc('revenue', 20250701, 7)
            qtr = fin.IS.qtr('revenue', 20250701, 7)
            np.testing.assert_allclose(acc.xs(1).revenue.to_numpy(), [500., 40., 80., 110., 150., 50., 90.])
            np.testing.assert_allclose(qtr.xs(1).revenue.to_numpy(), [np.nan, 40., 40., 30., 40., 50., 40.])
            self.assertTrue(pd.isna(acc.at[(2, 20241231), 'revenue']))

    def test_latest_ttm_accepts_estimated_basis_with_real_current_filing(self):
        periods = [20230630, 20230930, 20231231, 20240331, 20240930, 20241231, 20250331, 20250630, 20250930]
        raw = _rows(periods, [50., 90., 130., 20., 100., 140., 10., 70., 120.])
        with patch.object(fin.IS, 'gets', return_value=raw):
            ttm = fin.FinData('sales@ttm').get_hist(20251001, 6)
            self.assertEqual(ttm.attrs[fin._ESTIMATED], {(1, 20240630), (1, 20250630)})
            self.assertEqual(ttm.at[(1, 20240630), 'revenue'], 140.)
            self.assertEqual(ttm.at[(1, 20250630), 'revenue'], 150.)
            self.assertEqual(ttm.at[(1, 20250930), 'revenue'], 160.)
        with patch.object(fin.IS, 'gets', return_value=raw.iloc[:-1]):
            self.assertEqual(fin.IS.ttm_latest('revenue', 20250701).at[1], 150.)
            self.assertEqual(fin.IS.ttm('revenue', 20250701).iloc[-1, 0], 150.)
            history = fin.IS.ttm('revenue', 20250701, 6, ffill=True)
            self.assertEqual(history.iloc[-1, 0], 150.)
            self.assertIn((1, 20250630), history.attrs[fin._ESTIMATED])
            with fin.strict_financial_history():
                self.assertTrue(pd.isna(fin.IS.ttm_latest('revenue', 20250701).at[1]))
            self.assertTrue(pd.isna(fin.IS.yoy_latest('revenue', 20250701, yoy_method='acc').at[1]))

    def test_consecutive_gaps_use_same_year_anchors_only(self):
        raw = _rows([20231231, 20240331, 20241231, 20250331, 20250630],
                    [60., 20., 110., 35., 70.], announced=[20240301, 20240430, 20250331, 20250430, 20250701])
        with patch.object(fin.IS, 'gets', return_value=raw):
            self.assertEqual(fin.IS.qtr_latest('revenue', 20250330).at[1], 20.)
            year = fin.IS.qtr('revenue', 20250331, 4)
            np.testing.assert_allclose(year.revenue, [20., 30., 30., 30.])
            self.assertEqual(fin.IS.ttm_latest('revenue', 20250701).at[1], 130.)
            self.assertEqual(fin.IS.ttm('revenue', 20250701, 9).iloc[-1, 0], 130.)

    def test_latest_panel_observes_late_filing_without_revising_earlier_dates(self):
        raw = _rows([20240331, 20240930, 20241231, 20250331, 20250630, 20240630],
                    [20., 100., 140., 10., 70., 65.],
                    announced=[20240430, 20241031, 20250430, 20250430, 20250710, 20250715])
        days = pd.Index([20250709, 20250710, 20250714, 20250715, 20250716])
        with patch.object(fin.IS, 'gets', return_value=raw), fin.financial_observation_cache():
            panel = fin.FinData.latest_panel('sales@ttm', days)
            direct = [fin.IS.ttm_latest('revenue', int(day)).at[1] for day in days]
        np.testing.assert_allclose(panel[1].to_numpy(), [130., 150., 150., 145., 145.])
        np.testing.assert_allclose(panel[1].to_numpy(), np.asarray(direct, dtype=float))

    def test_latest_blank_or_excluded_filing_cannot_be_replaced_by_earlier_value(self):
        raw = _rows([20240331, 20240930, 20241231, 20250331, 20250630],
                    [20., 100., 140., 10., np.nan])
        with patch.object(fin.IS, 'gets', return_value=raw):
            self.assertTrue(pd.isna(fin.IS.ttm_latest('revenue', 20250701).at[1]))
            self.assertTrue(pd.isna(fin.IS.qtr_latest('revenue', 20250701).at[1]))
        prepared = raw.iloc[:-1].reset_index().rename(columns={'f_ann_date': 'ann_date', 'update_flag': '_flag'})
        prepared.attrs[fin._EXCLUDED_DATES] = ((1, 20250630, 20250701),)
        with patch.object(fin, '_prepare_filings', return_value=prepared):
            self.assertEqual(fin.IS.ttm_latest('revenue', 20250630).at[1], 130.)
            h = fin.IS.ttm('revenue', 20250701, 6)
            self.assertTrue(fin.financial_disclosure_blocked(h).at[(1, 20250630)])
            self.assertTrue(pd.isna(fin.IS.ttm_latest('revenue', 20250701).at[1]))

    def test_annual_only_disclosures_do_not_create_interim_ttm(self):
        raw = _rows([20231231, 20241231], [140., 180.])
        with patch.object(fin.IS, 'gets', return_value=raw):
            view = fin.IS.ttm('revenue', 20250101, 9)
        self.assertEqual(view.revenue.dropna().tolist(), [140., 180.])

    def test_supplier_ebit_and_vendor_fcfe_do_not_fill_cumulative_gaps(self):
        raw = _rows([20240331, 20240930], [20., 110.], field='ebit')
        vendor = raw.rename(columns={'f_ann_date': 'ann_date', 'ebit': 'fcfe'})
        with patch.object(fin.IS, 'gets', return_value=raw), patch.object(fin.INDI, 'gets', return_value=vendor):
            self.assertTrue(pd.isna(fin.IS.acc('ebit', 20241001, 4).at[(1, 20240630), 'ebit']))
            self.assertTrue(pd.isna(fin.INDI.acc('fcfe', 20241001, 4).at[(1, 20240630), 'fcfe']))

    def test_latest_composite_matches_report_period_when_a_basis_is_estimated(self):
        sales = _rows([20240331, 20240930], [20., 100.])
        gp = _rows([20240331, 20240630, 20240930], [5., 15., 35.], field='gross_margin',
                   announced=[20240430, 20240831, 20241031]).rename(columns={'f_ann_date': 'ann_date'})
        ratio = fin.FinData('gp@qtr / sales@qtr')
        with patch.object(fin.IS, 'gets', return_value=sales), patch.object(fin.INDI, 'gets', return_value=gp):
            self.assertTrue(pd.isna(ratio.get_latest(20241001).at[1]))
            self.assertEqual(ratio.get_latest(20241101).at[1], .5)

    def test_growth_keeps_disputed_base_provenance(self):
        raw = _rows([20240331, 20240331, 20250331], [10., 12., 30.])
        with patch.object(fin.IS, 'gets', return_value=raw):
            for method in ('acc', 'qtr', 'ttm'):
                change = fin.IS.yoy('revenue', 20250401, 3, yoy_method=method)
                self.assertTrue(fin.financial_disclosure_blocked(change).at[(1, 20250331)])
                self.assertTrue(pd.isna(change.at[(1, 20250331), 'revenue']))

    def test_exact_annual_and_semiannual(self):
        raw = _rows([20231231, 20240630, 20241231], [10., 50., 100.], field='total_assets')
        with patch.object(fin.BS, 'gets', return_value=raw):
            history = fin.BS.qtr('total_assets', 20250101, 5)
            np.testing.assert_allclose(history.total_assets, [10., 30., 50., 75., 100.])
        annuals = _rows([20221231, 20241231], [50., 90.])
        with patch.object(fin.IS, 'gets', return_value=annuals):
            np.testing.assert_allclose(fin.IS.acc('revenue', 20250101, 3, year_only=True).revenue, [50., 70., 90.])
        with patch.object(fin.IS, 'gets', return_value=raw.rename(columns={'total_assets': 'ebitda'})):
            self.assertTrue(pd.isna(fin.IS.acc('ebitda', 20250101, 5).at[(1, 20240331), 'ebitda']))

    def test_lastn_one_and_latest_keep_preexisting_balance_policy(self):
        # A balance rolling window used to carry forward 10 and 50. A new
        # historical midpoint may not silently change a single-value query.
        raw = _rows([20231231, 20240630, 20241231], [10., 50., 100.], field='total_assets')
        with patch.object(fin.BS, 'gets', return_value=raw):
            self.assertEqual(fin.BS.ttm_latest('total_assets', 20250101).at[1], 44.)
            self.assertEqual(fin.BS.ttm('total_assets', 20250101, 1).iloc[-1, 0], 44.)
            self.assertEqual(fin.FinData('ta@ttm').get_hist(20250101, 1).iloc[-1, 0], 44.)
            self.assertTrue(pd.isna(fin.BS.ttm('total_assets', 20250101, 5).iloc[-1, 0]))

    def test_per_issuer_latest_uses_its_own_window_boundary(self):
        raw = pd.concat([
            _rows([20231231, 20240630, 20240930, 20241231], [10., 50., 60., 70.], field='total_assets'),
            _rows([20250331], [1.], field='total_assets', secid=2),
        ])
        with patch.object(fin.BS, 'gets', return_value=raw):
            ttm = fin.BS.ttm('total_assets', 20250401, 5)
            self.assertTrue(pd.isna(ttm.at[(1, 20241231), 'total_assets']))
            delta = fin.BS.qoq('total_assets', 20250401, 5)
            self.assertEqual(delta.attrs[fin._ESTIMATED], {(1, 20240331), (1, 20240630)})

    def test_vendor_change_request_does_not_treat_warmup_as_a_history_request(self):
        raw = _rows([20230930, 20240331, 20240630, 20241231], [10., 50., 60., 100.], field='total_assets')
        with patch.object(fin.BS, 'gets', return_value=raw):
            for query, expected in [(DATAVENDOR.get_fin_qoq, 100 / 60 - 1), (DATAVENDOR.get_fin_yoy, 9.)]:
                np.testing.assert_allclose(query('ta@qtr', 20250101, 1).to_numpy(), [[expected]])
                self.assertTrue(pd.isna(query('ta@qtr', 20250101, 2).iloc[-1, 0]))

    def test_surprise_requires_announced_values_before_using_prior_profit(self):
        raw = _rows([20240331, 20240630, 20240930, 20240630], [20., np.nan, 100., 45.],
                    announced=[20240401, 20240801, 20241001, 20241101])
        announcements = pd.DataFrame({'secid': [1, 1], 'end_date': [20240630, 20240930],
                                      'ann_date': [20240801, 20241001]}).set_index(fin._PIT_KEYS)
        reports = pd.DataFrame({'secid': [1], 'report_date': [20240901], 'org_name': ['X'],
                                'quarter': ['2024Q4'], 'op_rt': [.013]})
        with (patch.object(fin.IS, 'gets', return_value=raw),
              patch.object(fin.IS, 'get_ann_dt', return_value=announcements),
              patch.object(DATAVENDOR.ANALYST, 'get_trailing_reports', return_value=reports)):
            self.assertTrue(pd.isna(surprise.get_profit_outperform(20241031, 'sales').at[1]))
            np.testing.assert_allclose(surprise.get_profit_outperform(20241101, 'sales').to_numpy(), [12.5 / 130])
            late = announcements.reset_index().assign(end_date=[20240331, 20240930]).set_index(fin._PIT_KEYS)
            with patch.object(fin.IS, 'get_ann_dt', return_value=late):
                self.assertTrue(surprise.get_profit_outperform(20241101, 'sales').dropna().empty)
                with fin.frozen_financial_replay():
                    np.testing.assert_allclose(surprise.get_profit_outperform(20241101, 'sales').to_numpy(),
                                               [12.5 / 130])

    def test_forecast_base_must_be_a_reported_annual_result(self):
        raw = _rows([20221231, 20241231], [100., 120.])
        with (patch.object(fin.IS, 'gets', return_value=raw),
              patch.object(DATAVENDOR.ANALYST, 'get_val_est', return_value=pd.Series({1: 150.}))):
            self.assertEqual(fin.IS.acc('revenue', 20250401, 2, year_only=True).iloc[0, 0], 110.)
            self.assertTrue(pd.isna(forecast.val_cagr(20250401, 'sales').at[1]))

    def test_pead_cannot_use_an_earlier_positive_quarter_or_estimated_growth(self):
        raw = _rows([20240331, 20240930, 20241231, 20250331, 20250630, 20240630],
                    [10., 40., 50., 20., 80., 25.], field='n_income_attr_p',
                    announced=[20240410, 20241010, 20250301, 20250410, 20250801, 20250901])
        announcements = pd.DataFrame({'secid': [1], 'end_date': [20250630], 'td_forward': [20250801]})
        with (patch.object(fin.IS, 'gets', return_value=raw),
              patch.object(fin.IS, 'get_ann_dt', return_value=announcements.set_index(fin._PIT_KEYS))):
            self.assertTrue(momentum_pead.get_profit_ann_dt(20250831).empty)
            with fin.frozen_financial_replay():
                self.assertEqual(momentum_pead.get_profit_ann_dt(20250831).date.to_list(), [20250801])
            self.assertEqual(momentum_pead.get_profit_ann_dt(20250901).date.to_list(), [20250801])

    def test_pead_cache_separates_frozen_and_current_formula_in_both_orders(self):
        from contextlib import nullcontext

        calc = momentum_pead.PeadCalculator
        self.addCleanup(calc._for_date.cache_clear)
        with (patch.object(calc, 'calc_ann_cal', autospec=True) as calendar,
              patch.object(calc, 'calc_pead_quotes')):
            for order in [(True, False), (False, True)]:
                calc._for_date.cache_clear()
                instances = []
                for frozen in order:
                    with fin.frozen_financial_replay() if frozen else nullcontext():
                        obj = calc.get(20250831)
                        self.assertIs(calc.get(20250831), obj)
                        instances.append(obj)
                self.assertIsNot(*instances)
            self.assertEqual(calendar.call_count, 4)

    def test_legacy_replay_context_isolates_cache_and_keeps_original_policy(self):
        raw = _rows([20240331, 20240930, 20241231], [10., 30., 80.])
        with (patch.object(fin.IS, 'gets', return_value=raw),
              patch.object(fin.BS, 'gets', return_value=raw.rename(columns={'revenue': 'total_assets'})),
              fin.financial_observation_cache()):
            outer = fin._observation_cache.get()
            self.assertEqual(fin.IS.acc('revenue', 20250101, 4).at[(1, 20240630), 'revenue'], 20.)
            with fin.strict_financial_history():
                self.assertIsNot(fin._observation_cache.get(), outer)
                self.assertTrue(pd.isna(fin.IS.acc('revenue', 20250101, 4).at[(1, 20240630), 'revenue']))
                self.assertEqual(fin.BS.qtr('total_assets', 20250101, 4).at[(1, 20240630), 'total_assets'], 10.)
            self.assertIs(fin._observation_cache.get(), outer)
            self.assertEqual(fin.IS.acc('revenue', 20250101, 4).at[(1, 20240630), 'revenue'], 20.)

    def test_lagged_ttm_reads_earlier_comparables_without_widening_outputs(self):
        # The nine-period request on 2019-09-11 used to start loading at
        # 2015Q2. With the latest filing in 2017Q4, 2016Q1 still needs 2015Q1.
        periods = fin.CALENDAR.qe_within(20150331, 20171231).tolist()
        values = [-22007515.22, 2., 3., 22765728.30, -2947036.15, *range(6, 13)]
        raw = pd.concat([_rows(periods, values, secid=300094),
                         _rows([20150331], [33.], secid=2),
                         _rows([20150331, 20180331], [11., 22.], secid=3),
                         _rows([20150331], [999.], secid=300094, announced=[20190912])])

        def load(dates, *args, **kwargs):
            return raw.loc[raw.index.isin(dates)]

        with patch.object(fin.IS, 'gets', side_effect=load):
            short = fin.IS.ttm('revenue', 20190911, 9)
            long = fin.IS.ttm('revenue', 20190911, 10)
            value = short.xs(20160331, level='end_date').revenue.to_numpy()
            np.testing.assert_allclose(value, [41826207.37], rtol=1e-12)
            pd.testing.assert_frame_equal(short.loc[[300094]], long.loc[[300094]].tail(9))
            self.assertNotIn(2, short.index.get_level_values('secid'))
            self.assertEqual(short.loc[3].index.tolist(), [20180331])
            with fin.strict_financial_history():
                legacy = fin.IS.ttm('revenue', 20190911, 9)
                self.assertTrue(pd.isna(legacy.at[(300094, 20160331), 'revenue']))

    def test_lagged_ttm_keeps_prior_annual_estimation_anchors(self):
        periods = fin.CALENDAR.qe_within(20140630, 20170630).tolist()
        raw = _rows(periods, [20., 30., np.nan, 14., 28., *range(6, 14)])
        with patch.object(fin.IS, 'gets', side_effect=lambda dates, *a, **kw: raw.loc[raw.index.isin(dates)]):
            frame = fin.IS.ttm('revenue', 20190911, 9)
            # Prior annual = 30 + (10 + 14) / 2 = 42. TTM = 28 + 42 - 20.
            self.assertEqual(frame.at[(1, 20150630), 'revenue'], 50.)
            self.assertEqual(len(frame), 9)
            self.assertIn((1, 20150630), frame.attrs[fin._ESTIMATED])

    def test_lagged_comparable_conflict_blocks_and_future_disclosure_is_ignored(self):
        periods = fin.CALENDAR.qe_within(20150331, 20180331).tolist()
        raw = pd.concat([_rows(periods, list(range(13))), _rows([20150331], [111.]),
                         _rows(periods, [400., *range(1, 13)], secid=2, announced=[20190912, *periods[1:]])])
        with patch.object(fin.IS, 'gets', side_effect=lambda dates, *a, **kw: raw.loc[raw.index.isin(dates)]):
            frame = fin.IS.ttm('revenue', 20190911, 9, ffill=True)
            self.assertTrue(pd.isna(frame.at[(1, 20160331), 'revenue']))
            self.assertTrue(fin.financial_disclosure_blocked(frame).at[(1, 20160331)])
            self.assertEqual(frame.at[(2, 20160331), 'revenue'], 6.5)
