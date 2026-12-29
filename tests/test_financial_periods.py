"""Complete financial downloads, safe replacement and point-in-time field regressions."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.download.tushare.basic import financial as fin
from src.data.download.tushare.basic import FinaFetcher
from src.data.download.tushare.task.t02_fina import CashFlow, FinaIndicator
from src.data.loader import BS, DATAVENDOR, IS
from src.data.loader.financial_data import FDataAccess
from src.proj import DB, Dates
from src.proj.db import Load, Save
from src.proj.db.io.vendor_versions import legacy_rows, observed_rows
from src.res.factor.calculator import FactorCalculator

__all__ = []


def _rows(size=7):
    return pd.DataFrame(dict(ts_code=[f'{i:06d}.SZ' for i in range(1, size + 1)],
                             end_date='20250630', ann_date='20250826', f_ann_date='20250826',
                             update_flag='1', report_type='1', comp_type='1',
                             n_cashflow_act=10., free_cashflow=np.nan))


class DownloadTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch('src.data.download.tushare.basic.financial_history._root', return_value=root))

    def test_short_pages_overlap_actual_length_and_probe_eof(self):
        rows = _rows(6401)
        rows.loc[6400, 'ts_code'] = rows.ts_code.iloc[6399]
        calls = []

        def api(period, offset, limit):
            self.assertEqual(period, '20250630')
            calls.append(offset)
            return rows.iloc[offset:offset + min(limit, 6400)]

        guard = Mock()
        result = fin.fetch_period('cashflow', 20250630, api, limit=9000, checkpoint=guard)
        self.assertEqual(calls, [0, 6399, 6400, 6401])
        self.assertEqual(guard.call_count, len(calls))
        self.assertEqual(result.ts_code.tolist(), rows.ts_code.tolist())
        self.assertTrue(result.free_cashflow.isna().all())

    def test_all_nine_endpoint_parameters(self):
        rows = _rows(1).assign(eps=1., fcfe=1., fcff=1., total_assets=1., total_liab=1.,
                               revenue=1., n_income_attr_p=1., rd_exp=0.)
        for key in fin.APIS:
            calls = []

            def api(offset, limit, **params):
                calls.append(params)
                return rows.iloc[offset:offset + limit]

            self.assertEqual(len(fin.fetch_period(key, 20250630, api)), 1)
            name = 'end_date' if key in ('disclosure', 'dividend') else 'period'
            self.assertEqual(calls, [{name: '20250630'}] * 3)

    def test_invalid_page_sequences_never_return_a_partial_result(self):
        rows = _rows(3)
        for pages in ([rows, rows], [rows, rows.iloc[:0]], [rows, rows.tail(1), rows.head(1)],
                      [rows, rows.tail(1).drop(columns='update_flag')], [rows.assign(end_date=20250331)],
                      [rows.assign(ts_code=None)], [rows.drop(columns='n_cashflow_act')]*2 + [rows.iloc[:0]]):
            with self.assertRaises(ValueError):
                fin.fetch_period('cashflow', 20250630, Mock(side_effect=pages))

    def test_main_business_split_and_future_overflow(self):
        records = pd.DataFrame({'ts_code': '000001.SZ', 'end_date': '20241231',
                                'bz_code': np.resize(list('PDIS'), 100003), 'bz_item': np.arange(100003)})
        def api(period, offset, limit, **filters):
            df = records if not filters else records.loc[records.bz_code.eq(filters['type'])]
            page = df.iloc[offset:offset + limit].assign(end_date=period)
            # A nullable amount in a typed partition can promote its dtype.
            profit = page.bz_item.where(page.bz_code != 'S')
            if filters:
                profit = None if filters['type'] == 'S' else page.bz_item.astype(int)
            return page.assign(bz_sales=page.bz_item.astype(float if filters else int), bz_profit=profit)
        frame = fin.fetch_period('mainbz', 20241231, api, limit=10000)
        self.assertEqual(sorted(frame.bz_item), list(range(len(records))))
        with self.assertRaisesRegex(ValueError, 'OFFSET LIMIT.*mainbz.*20261231.*offset='):
            fin.fetch_period('mainbz', 20261231, api, limit=10000)
        records.loc[0, 'bz_code'] = 'X'
        with self.assertRaisesRegex(ValueError, 'unaccounted'):
            fin.fetch_period('mainbz', 20241231, api, limit=10000)

    def test_daily_replacement_invalidates_a_cached_prefix_despite_equal_overlap(self):
        rows = _rows(5)
        calls = []

        def api(period, offset, limit):
            calls.append(offset)
            return rows.iloc[offset:offset + limit]

        with TemporaryDirectory() as tmp, patch.object(fin.TushareIterateFetcher, 'base_path', Path(tmp) / 'cache'):
            path = Path(tmp) / 'destination'
            guard = Mock(side_effect=[None, InterruptedError()])
            with self.assertRaises(InterruptedError):
                fin.fetch_period('cashflow', 20250630, api, limit=3, checkpoint=guard)
            path.touch()
            rows.loc[0, 'n_cashflow_act'] = 99.
            result = fin.fetch_period('cashflow', 20250630, api, limit=3, checkpoint=Mock(), expected=path.stat())
            self.assertEqual(calls[:2], [0, 0])
            self.assertEqual(result.n_cashflow_act.iloc[0], 99.)

    def test_daily_fetcher_does_not_publish_after_network_failure(self):
        with (patch.object(CashFlow, 'api', Mock()), patch.object(CashFlow, 'check_server_down', return_value=False),
              patch.object(CashFlow, 'locked_fetch', side_effect=[_rows(), TimeoutError(), TimeoutError(), TimeoutError()]),
              patch.object(DB, 'save') as save):
            with self.assertRaises(TimeoutError):
                CashFlow().update_dates([20250630])
            save.assert_not_called()

    def test_latest_snapshot_without_overwriting_a_newer_daily_update(self):
        rows = _rows(20).assign(secid=range(1, 21))
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'period.feather'
            Save.df(rows, path)
            initial = path.stat()
            prior = path.read_bytes()
            table = Mock()
            table.path_exact.return_value = path
            with (patch.object(DB, 'DBPath', return_value=table), patch.object(DB, 'load', return_value=pd.DataFrame()),
                  patch.object(DB, 'save', side_effect=lambda df, *a, **kw: Save.df(df, path)) as save):
                for short in (rows.iloc[:0], rows.assign(f_ann_date=None)):
                    with self.assertRaises(ValueError):
                        fin.publish_period('cashflow', 20250630, short)
                save.assert_not_called()
                self.assertEqual(prior, path.read_bytes())
                latest = rows.copy()
                latest.loc[0, 'f_ann_date'] = '20251201'
                self.assertTrue(fin.publish_period('cashflow', 20250630, latest, expected=initial))
                self.assertFalse(fin.publish_period('cashflow', 20250630, rows, expected=initial))
                self.assertEqual(save.call_count, 1)
                stored = Load.df(path)
                self.assertEqual(len(stored), 21)
                self.assertEqual(len(observed_rows(stored)), 20)
                self.assertEqual(observed_rows(stored).f_ann_date.iloc[-1], '20251201')
                self.assertFalse((path.parent / '.filing_history').exists())

    def test_vendor_removals_record_disappearance_and_retain_previous_values(self):
        baseline = _rows(100).assign(secid=range(1, 101))
        pool = pd.DataFrame(dict(secid=range(1, 81), list_dt=20100101, delist_dt=99991231))
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'period.feather'
            Save.df(baseline, path)
            table = Mock()
            table.path_exact.return_value = path
            with (patch.object(DB, 'DBPath', return_value=table), patch.object(DB, 'load', return_value=pool),
                  patch.object(fin.CALENDAR, 'today', return_value=20261213),
                  patch.object(DB, 'save', side_effect=lambda df, *a, **kw: Save.df(df, path)) as save):
                codes = [*range(1, 81), *range(101, 121)]
                replacement = baseline.assign(secid=codes, ts_code=[f'{code:06d}.SZ' for code in codes])
                self.assertTrue(fin.publish_period('cashflow', 20250630, replacement))
                self.assertEqual(set(observed_rows(Load.df(path)).secid), set(replacement.secid))
                self.assertTrue(fin.publish_period('cashflow', 20250630, replacement.copy()))
                self.assertEqual(len(legacy_rows(Load.df(path))), 120)
                with patch.object(fin.Logger, 'warning') as warn:
                    self.assertTrue(fin.publish_period('cashflow', 20250630, baseline.iloc[14:]))
                self.assertTrue(any('disappearance' in call.args[0] for call in warn.call_args_list))
                self.assertEqual(save.call_count, 2)

    def test_provider_outage_does_not_extend_the_normal_download_window(self):
        with (patch.object(FinaFetcher, 'target_dates', return_value=Dates([20270630])),
              patch.object(DB, 'load') as load):
            self.assertEqual(list(FinaIndicator().target_dates()), [20270630])
            load.assert_not_called()

    def test_flag_and_field_coverage_are_independent(self):
        rows = _rows(200).assign(secid=range(200))
        issues = fin.coverage_issues('cashflow', rows.assign(update_flag='0'), rows)
        self.assertEqual(issues, ['update_flag=1 0/200 (previous 200)'])
        issues = fin.coverage_issues('cashflow', rows.assign(update_flag=None, n_cashflow_act=np.nan), rows)
        self.assertEqual({i.split()[0] for i in issues}, {'n_cashflow_act', 'update_flag', 'update_flag=1'})

    def test_sparse_fields_are_informational_unless_they_regress(self):
        rows = _rows(5603).assign(secid=range(5603), update_flag=0.)
        rows.loc[:16, 'update_flag'] = 1.
        rows.loc[:2, 'free_cashflow'] = 8.
        issues, details = fin._coverage('cashflow', rows, rows.copy())
        self.assertEqual(issues, [])
        self.assertEqual(details, ['free_cashflow 3/5603 (previous 3)', 'update_flag=1 17/5603 (previous 17)'])
        self.assertEqual(fin.coverage_issues('cashflow', rows.assign(free_cashflow=np.nan), rows),
                         ['free_cashflow 0/5603 (previous 3)'])
        indicators = rows.iloc[:5600].assign(eps=1., fcff=rows.free_cashflow, fcfe=rows.free_cashflow)
        issues, details = fin._coverage('indicator', indicators, indicators)
        self.assertEqual(issues, [])
        self.assertEqual(details[:2], ['fcff 3/5600 (previous 3)', 'fcfe 3/5600 (previous 3)'])
        issues = fin.coverage_issues('indicator', indicators.assign(fcff=np.nan, fcfe=np.nan, eps=np.nan), indicators)
        self.assertEqual({item.split()[0] for item in issues}, {'fcff', 'fcfe', 'eps'})

    def test_computed_coverage_uses_visible_filings(self):
        from src.data.loader import financial_data
        frame = pd.DataFrame(dict(fcf=[1.] * 100, fcff=[np.nan] * 100, fcfe=[2.] * 100))
        with (patch.object(fin.CALENDAR, 'qe_trailing', return_value=[20260630, 20260930]),
              patch.object(financial_data, '_free_cash_flow_at', side_effect=[pd.DataFrame(), frame]) as query,
              patch.object(fin.Logger, 'warning') as warn):
            financial_data.report_free_cash_coverage(20261218)
        query.assert_called_with(20261218, (20260930,))
        warn.assert_called_once_with('Computed cash flow 20260930 as of 20261218: fcf=100/100, fcff=0/100, fcfe=100/100')


class FilingTest(unittest.TestCase):
    def test_reviewed_rd_and_listing_boundary(self):
        raw = pd.DataFrame(dict(secid=[874627, 920107, 920107], end_date=[20250630, 20251231, 20260630],
                                f_ann_date=[20250827, 20260804, 20260729], update_flag=1,
                                rd_exp=[22700092.46, np.nan, np.nan])).set_index('end_date')
        with patch.object(IS, 'gets', return_value=raw):
            self.assertNotIn(920107, IS.ttm_latest('rd_exp', 20260816))
            self.assertAlmostEqual(IS.ttm_latest('rd_exp', 20260817).loc[920107], 39539681.52)
        self.assertTrue(raw.rd_exp.isna().iloc[-1])
        assert IS.supplements is not None
        aliases = IS.supplements.alias(pd.DataFrame(dict(secid=[832317, 832317],
                                                        end_date=[20211231, 20230630])), 20230901)
        self.assertEqual(aliases.secid.tolist(), [688287, 832317])

    def test_core_ratio_retains_detailed_expenses_when_later_summary_is_sparse(self):
        income = pd.DataFrame(dict(secid=920107, end_date=[20250630, 20251231, 20260630],
                                   f_ann_date=[20260729, 20260804, 20260729], update_flag=1, comp_type='1',
                                   n_income_attr_p=[61113500., 111120922.22, 62616000.], total_cogs=np.nan,
                                   rd_exp=np.nan, biz_tax_surchg=[np.nan, 4989698.65, np.nan],
                                   sell_exp=[np.nan, 81757583.9, np.nan], admin_exp=[np.nan, 33385457.73, np.nan],
                                   fin_exp=[np.nan, 7324153.54, np.nan])).set_index('end_date')
        indicator = pd.DataFrame(dict(secid=920107, end_date=[20250630, 20251231, 20260630],
                                      ann_date=[20250827, 20260803, 20260728], update_flag=1,
                                      gross_margin=[152341309.16, 288790072.24, 153491625.16])).set_index('end_date')
        with (patch.object(IS, 'gets', return_value=income),
              patch.object(DATAVENDOR.INDI, 'gets', return_value=indicator),
              patch.object(DATAVENDOR, 'secid', return_value=pd.Index([920107], name='secid'))):
            result = FactorCalculator.get('npro_core_ratio')(20260909)
            np.testing.assert_allclose(result.npro_core_ratio, [1.0672645139695784])

    def test_withdrawal_cannot_be_forward_filled_or_override_a_later_disclosure(self):
        raw = pd.DataFrame(dict(secid=600927, end_date=20250930, f_ann_date=[20251029, 20260105],
                                update_flag=1, inventories=[0., 23.])).set_index('end_date')
        with patch.object(BS, 'gets', return_value=raw):
            self.assertEqual(BS.acc_latest('inventories', 20251205)[600927], 1500430000.24)
            # balance/600927.json dates the notice to Dec 6 and makes it available the next day.
            self.assertEqual(BS.acc_latest('inventories', 20251206)[600927], 1500430000.24)
            self.assertTrue(np.isnan(BS.acc_latest('inventories', 20251207)[600927]))
            self.assertTrue(np.isnan(BS.acc_latest('inventories', 20260104)[600927]))
            self.assertEqual(BS.acc_latest('inventories', 20260105)[600927], 23.)

    def test_missing_expenses_and_quarters_remain_missing(self):
        raw = pd.DataFrame(dict(secid=1, comp_type='1', total_cogs=30., admin_exp=10.,
                                end_date=[20171231, 20180630, 20181231, 20190630],
                                f_ann_date=[20180330, 20180830, 20190330, 20190830],
                                update_flag=1, rd_exp=[np.nan, np.nan, 3., np.nan],
                                ebitda=[10., 6., 12., 7.])).set_index('end_date')
        with patch.object(IS, 'gets', return_value=raw):
            self.assertTrue(np.isnan(IS.acc_latest('rd_exp', 20180831)[1]))
            self.assertEqual(IS.acc_latest('core_rd_exp', 20180831)[1], 0.)
            self.assertTrue(np.isnan(IS.ttm_latest('core_rd_exp', 20190901)[1]))
            self.assertTrue(np.isnan(IS.qtr_latest('ebitda', 20190901)[1]))
            self.assertEqual(IS.ttm_latest('ebitda', 20190901)[1], 13.)

    def test_semiannual_ebitda_uses_calendar_lags(self):
        dates = [20220630, 20221231, 20230630, 20231231, 20240630, 20241231, 20250630]
        rows = pd.DataFrame(dict(secid=1, end_date=dates, f_ann_date=dates, update_flag=1,
                                 ebitda=[3., 8., 5., 12., 8., 20., 12.])).set_index('end_date')
        with patch.object(IS, 'gets', return_value=rows), patch.object(FDataAccess, 'supplements', None):
            np.testing.assert_allclose(IS.yoy('ebitda', 20250831, yoy_method='ttm')['ebitda'], [24 / 15 - 1])
            self.assertTrue(pd.isna(IS.qoq('ebitda', 20250831, qoq_method='ttm').iloc[-1, 0]))

    def test_fcfe_uses_normal_coverage_validation(self):
        factor = FactorCalculator.get('fcfetop_qtr')
        df = pd.DataFrame(dict(secid=range(500), fcfetop_qtr=np.nan))
        with self.assertRaises(ValueError):
            factor.validate_value(df, 20261031, strict=True)
        self.assertIsNotNone(factor.validate_value(df.assign(fcfetop_qtr=0.), 20261031, strict=True))
