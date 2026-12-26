"""Regression tests for as-of versions, sampled dates and degenerate ratios."""
from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

from src.data.loader import financial_data as fin
from src.data.loader.access import DateDataAccess
from src.data.util.df_collection import DFCollection, PLDFCollection
from src.proj import CALENDAR, Dates
from src.res.factor.defs.stock.level0.fundamental import growth_trend, valuation_static as valuation
from src.res.factor.defs.stock.level0.highfreq import hf_momentum as hf
from src.shared.numeric.ratios import positive_ratio

__all__ = ['DisclosureTest', 'SessionSamplingTest', 'EnterpriseValueTest', 'ApmTest']


class DisclosureTest(unittest.TestCase):
    def setUp(self):
        # These mocked panels specify the entire universe.
        self.enterContext(fin.financial_replay_v2_inputs())
        self.raw = pd.DataFrame(
            [(1, 20231231, 20240425, '1', 10.),
             (1, 20231231, 20240802, '0', 14.),
             (1, 20231231, 20240802, '1', 13.),
             (2, 20231231, 20240430, '1', 8.),
             (2, 20231231, 20240430, '1', 8.),
             (3, 20231231, 20240430, '1', 21.),
             (3, 20231231, 20240430, '1', 22.),
             (3, 20230930, 20231030, '1', 18.),
             (4, 20231231, 20240425, '1', 4.),
             (4, 20231231, 20240802, '0', 6.)],
            columns=['secid', 'end_date', 'ann_date', 'update_flag', 'revenue'])

    def test_actual_disclosure_precedes_flag_and_shuffle(self):
        for day, value in [(20240424, None), (20240425, 10.), (20240801, 10.), (20240802, 13.)]:
            original = fin._select_pit_rows(self.raw, 'revenue', day, 'income')
            shuffled = fin._select_pit_rows(self.raw.sample(frac=1, random_state=4), 'revenue', day, 'income')
            pd.testing.assert_frame_equal(original, shuffled)
            self.assertEqual(original['revenue'].get((1, 20231231)), value)
        self.assertEqual(original.loc[(4, 20231231), 'revenue'], 6.)
        self.assertEqual(original.loc[(2, 20231231), 'revenue'], 8.)
        self.assertTrue(pd.isna(original.loc[(3, 20231231), 'revenue']))
        with patch.object(fin.IS, 'gets', return_value=self.raw.rename(
                columns={'ann_date': 'f_ann_date'}).set_index('end_date')):
            hist = fin.IS.acc('revenue', 20240802, 6, ffill=True)
            self.assertTrue(pd.isna(hist.loc[(3, 20231231), 'revenue']))
            self.assertTrue(np.isnan(fin.IS.acc_latest('revenue', 20240802).loc[3]))
            self.assertTrue(np.isnan(fin.IS.ttm_latest('revenue', 20240802).loc[3]))

    def test_quarter_and_ttm_recover_after_a_conflicting_cumulative_filing(self):
        periods = [20240331, 20240331, 20240630, 20240930, 20241231, 20250331, 20250630]
        rows = pd.DataFrame({'secid': 1, 'end_date': periods, 'f_ann_date': periods,
                             'update_flag': 1, 'revenue': [20., 21., 70., 100., 150., 5., 13.]})
        for missing_q2 in (False, True):
            raw = rows.loc[~rows.end_date.eq(20240630)] if missing_q2 else rows
            with self.subTest(missing_q2=missing_q2), patch.object(fin.IS, 'gets', return_value=raw.set_index('end_date')):
                quarters = fin.IS.qtr('revenue', 20250701, 6, ffill=True)
                ttm = fin.IS.ttm('revenue', 20250701, 6, ffill=True)
                expected = [np.nan, np.nan, np.nan if missing_q2 else 30., 50., 5., 8.]
                np.testing.assert_allclose(quarters['revenue'], expected)
                self.assertTrue(pd.isna(ttm.loc[(1, 20250331), 'revenue']))
                np.testing.assert_allclose(ttm['revenue'].tail(1).to_numpy(), [np.nan if missing_q2 else 93.])

    def test_indicator_versions_follow_actual_balance_disclosures(self):
        indicators = pd.DataFrame(dict(secid=1, end_date=20250630, ann_date=20250829,
                                       update_flag=1, bps=[4.1417, 4.1917]))
        balance = pd.DataFrame(dict(secid=1, ann_date='20250829', report_type='1', update_flag='1',
                                    f_ann_date=['20260228', '20250829'], total_share=100,
                                    total_hldr_eqy_exc_min_int=[414.17, 419.17]))
        with patch.object(fin.BS, 'get', return_value=balance):
            for day, expected in [(20250829, 4.1917), (20260227, 4.1917), (20260228, 4.1417)]:
                actual = fin._select_pit_rows(indicators, 'bps', day, 'indicator')
                self.assertEqual(actual.iloc[0, 0], expected)
            with (patch.object(fin.INDI, 'gets', return_value=indicators.set_index('end_date')),
                  patch.object(fin, '_disclosure_dates', side_effect=lambda access, _: np.array(
                      [20250829, 20260228] if access is fin.BS else [20250829]))):
                dates = pd.Index([20250829, 20260227, 20260228])
                panel = fin.FinData.latest_panel('indi@bps@acc', dates)
                self.assertEqual(panel[1].tolist(), [4.1917, 4.1917, 4.1417])
            ambiguous = indicators.assign(ts_code=['000001.SZ', '000002.SZ'])
            with patch.object(fin.INFO, 'get_desc', return_value=pd.DataFrame()):
                self.assertTrue(fin._select_pit_rows(ambiguous, 'bps', 20250829, 'indicator').bps.isna().all())
            balance.loc[1, 'total_share'] = 0
            self.assertTrue(fin._select_pit_rows(indicators, 'bps', 20250829, 'indicator').bps.isna().all())

    def test_resolve_original_code_and_company_type(self):
        raw = self.raw.loc[self.raw.secid.eq(3)].assign(
            ts_code=['000002.SZ', '000003.SZ', '000002.SZ'], comp_type=['1', '2', '1'])
        with patch.object(fin.INFO, 'get_desc', return_value=pd.DataFrame({'secid': [3], 'ts_code': ['000002.SZ']})):
            result = fin._select_pit_rows(raw, 'revenue', 20240501, 'balance')
        self.assertEqual(result.loc[(3, 20231231), 'revenue'], 21.)
        raw = raw.drop(columns='ts_code').assign(end_date=20231231)
        result = fin._select_pit_rows(raw, 'revenue', 20240501, 'balance')
        self.assertEqual(result.loc[(3, 20231231), 'revenue'], 21.)

    def test_panel_agrees_with_independent_queries_and_event_dates(self):
        raw = self.raw.loc[self.raw.secid.ne(3)].rename(columns={'ann_date': 'f_ann_date'}).set_index('end_date')
        dates = pd.Index([20240424, 20240425, 20240426, 20240801, 20240802, 20240805], name='date')

        def load(days, _table, field=None, **kwargs):
            rows = raw.loc[raw.index.isin(days)]
            return rows if field is None else rows[field]

        with patch.object(fin.IS, 'gets', side_effect=load), fin.financial_observation_cache():
            actual = fin.FinData.latest_panel('sales@acc', dates)
            expected = pd.DataFrame([fin.IS.acc_latest('revenue', day) for day in dates], index=dates)
        pd.testing.assert_frame_equal(actual, expected.sort_index(axis=1), check_names=False)

    def test_empty_source_only_returns_missing_observations(self):
        dates = pd.Index([20240424, 20240425], name='date')
        with patch.object(fin.IS, 'gets', return_value=pd.DataFrame()):
            result = fin.FinData.latest_panel('sales@ttm', dates)
        self.assertTrue(result.empty)
        pd.testing.assert_index_equal(result.index, dates)

    def test_qtr_operations_sort_periods_when_first_stock_has_short_history(self):
        periods = [20230331, 20230630, 20230930, 20231231, 20240331]
        pairs = [(1, period) for period in periods[-2:]] + [(2, period) for period in periods]
        history = pd.DataFrame({'revenue': [40., 50., 10., 20., 30., 40., 50.]},
                               index=pd.MultiIndex.from_tuples(pairs, names=['secid', 'end_date']))
        cumulative = history.groupby(['secid', history.index.get_level_values('end_date') // 10000]).cumsum()
        filings = cumulative.reset_index().assign(f_ann_date=lambda rows: rows.end_date, update_flag=1)
        with patch.object(fin.IS, 'gets', return_value=filings.set_index('end_date')):
            ttm = fin.IS.ttm('revenue', 20240501, 5)
            yoy = fin.IS.yoy('revenue', 20240501, 5, yoy_method='qtr')
        self.assertEqual(ttm.loc[(2, 20240331), 'revenue'], 140.)
        self.assertTrue(pd.isna(ttm.loc[(2, 20230630), 'revenue']))
        self.assertEqual(yoy.loc[(2, 20240331), 'revenue'], 4.)

    def test_rectangular_rolling_matches_independent_security_windows(self):
        rng = np.random.default_rng(23)
        index = pd.MultiIndex.from_product([range(12), range(19)], names=['secid', 'end_date'])
        rows = pd.DataFrame({'value': rng.normal(size=len(index))}, index=index)
        for size, method in ((4, 'sum'), (5, 'mean')):
            original = getattr(rows.groupby('secid').rolling(size), method)().droplevel(0)
            actual = getattr(rows.rolling(fin._QuarterWindow(19, size)), method)()
            pd.testing.assert_frame_equal(actual, original, check_exact=True)


class SessionSamplingTest(unittest.TestCase):
    def test_exact_cache_dates_and_concurrent_truncation(self):
        df = DFCollection(3, 'date')
        warm = [20250417, 20250418, 20250421, 20250422]
        for i, day in enumerate(warm):
            df.add(day, pd.DataFrame({'price': [i]}))
        requested = [20250417, 20250422]
        with ThreadPoolExecutor(max_workers=1) as pool:
            with df.reserve_dates(requested):
                pool.submit(df.truncate).result(timeout=5)
                self.assertEqual(df.gets(requested).index.tolist(), requested)
        df.truncate()
        self.assertEqual(df.gets(requested).index.tolist(), requested[1:])
        pl_cache = PLDFCollection(5, 'date')
        for i, day in enumerate(warm):
            pl_cache.add(day, pl.DataFrame({'price': [i]}))
        self.assertEqual(pl_cache.gets(requested)['date'].to_list(), requested)

    def test_cached_empty_days_keep_schema(self):
        collection = DFCollection(5, 'date')
        collection.add(20250422, pd.DataFrame(columns=['secid', 'price']))
        self.assertTrue(collection.gets([20250422]).empty)
        self.assertEqual(collection.columns(), ['secid', 'price'])

    def test_sample_from_end_and_lag_after_sampling(self):
        class Access(DateDataAccess):
            DB_KEYS = {'val': 'val'}

            def data_loader(self, date, data_type):
                return pd.DataFrame({'secid': [1], 'price': [float(date)]})

        access = Access()
        start, end = 20250414, 20250422
        access.gets(Dates(start, end), 'val')
        dates = Dates(start, end).dates[::-3][::-1]
        direct = access.get_specific_data(start, end, 'val', 'price', prev=False, pivot=True, date_step=3)
        delayed = access.get_specific_data(start, end, 'val', 'price', prev=True, pivot=True, date_step=3)
        self.assertEqual(direct.index.tolist(), dates.tolist())
        np.testing.assert_array_equal(direct.iloc[:, 0], dates)
        np.testing.assert_array_equal(delayed.iloc[:, 0], CALENDAR.offset(dates, -1, 'td'))


class EnterpriseValueTest(unittest.TestCase):
    def test_daily_and_history_use_the_same_dated_industry_rule(self):
        day = 20250422
        ids = pd.Index([1, 2], name='secid')
        valuations = pd.DataFrame({'secid': ids, 'total_mv': [100., 200.]})
        market = pd.DataFrame([[100., 200.]], index=[day], columns=ids)
        indus = pd.DataFrame({'indus': ['bank', 'other']}, index=ids)
        balances = {'total_liab': 70., 'bond_payable': 10., 'money_cap': 20.}

        def snapshot(field, _day):
            return pd.Series(balances[field], index=ids)

        def historical(expression, dates, *, absent):
            return pd.DataFrame(balances[expression.split('@')[1]], index=dates, columns=ids)

        with (patch.object(valuation.DATAVENDOR.TRADE, 'get_val', return_value=valuations),
              patch.object(valuation.DATAVENDOR.TRADE, 'get_specific_data', return_value=market),
              patch.object(valuation.DATAVENDOR.INFO, 'get_indus', return_value=indus),
              patch.object(valuation.DATAVENDOR.BS, 'acc_latest', side_effect=snapshot),
              patch.object(fin.FinData, 'latest_panel', side_effect=historical)):
            actual = valuation.get_ev(day)
            historic = valuation.get_ev_hist(day).loc[day]
            assert isinstance(historic, pd.Series)
            pd.testing.assert_series_equal(actual, historic, check_names=False)
        np.testing.assert_array_equal(actual, [110., 250.])


class ApmTest(unittest.TestCase):
    def test_market_is_independent_of_input_order(self):
        bars = pl.DataFrame({'secid': [1, 2, 1, 2], 'minute': [0, 0, 1, 1],
                             'time_flag': [0, 0, 1, 1], 'ret': [0.02, 0.04, -0.03, 0.01]})
        actual = hf._half_day_market(bars)
        self.assertTrue(actual.equals(hf._half_day_market(bars.reverse())))
        np.testing.assert_allclose(actual['mkt'].to_numpy(), [.03, -.01], atol=1e-15)

    def test_market_and_momentum_regression_direction(self):
        x = np.array([.01, .02, .03, .04])
        error = np.array([.001, -.001, -.001, .001])
        bars = pl.DataFrame({'secid': [1] * 4, 'mkt': x, 'ret': 2*x + error})
        np.testing.assert_allclose(hf.neutral_resid_pl(bars, 'mkt', 'ret')['resid'], error, atol=1e-15)
        index = pd.Index([1, 2, 3, 4], name='secid')
        with patch.object(hf, 'lm_resid', side_effect=lambda y, regressor: y - 2*regressor):
            actual = hf._apm_residual(pd.Series(2*x + error, index=index), pd.Series(x, index=index))
        np.testing.assert_allclose(actual, error, atol=1e-15)

    def test_invalid_pm_is_dropped_and_signed_boundary_retained(self):
        halves = pl.DataFrame({
            'secid': [1]*10 + [2]*2, 'date': [1,1,2,2,3,3,4,4,5,5,1,1],
            'time_flag': [0,1]*6, 'resid': [2e-6,1e-6,1e-6,-1e-6,99.,0.,99.,-1e-12,99.,float('inf'),2e-6,1e-6]})
        with patch.object(hf, 'neutral_resid_pl', side_effect=lambda frame, *_: frame):
            signal = hf._apm_signal(halves)
        self.assertAlmostEqual(signal.loc[1], (2-1)/2/np.std([2., -1.], ddof=1)/np.sqrt(2))
        self.assertTrue(np.isnan(signal.loc[2]))

    def test_undefined_positive_ratio_does_not_contaminate_window(self):
        rows = pl.DataFrame({'numerator': [2., 5., 0., 10.], 'denominator': [1., 0., 0., 2.]})
        ratio = positive_ratio(pl.col('numerator'), pl.col('denominator'))
        self.assertEqual(rows.select(ratio).to_series().to_list(), [2., None, None, 5.])
        self.assertEqual(rows.select(ratio.mean()).item(), 3.5)

    def test_growth_trend_rejects_cancellation_at_its_own_scale(self):
        index = pd.MultiIndex.from_product([[1, 2, 3], [20230331, 20230630, 20230930]],
                                           names=['secid', 'end_date'])
        data = pd.Series([-1e12, 0., 1e12 + 1e-4, -2., -4., -6., 2e-10, 4e-10, 6e-10], index=index)
        factors = growth_trend.calc_trend(data)
        self.assertTrue(pd.isna(factors.loc[1]))
        self.assertAlmostEqual(float(factors.loc[2]), .5)
        self.assertAlmostEqual(float(factors.loc[3]), .5)
