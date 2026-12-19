"""Verify that disputed indicators require unique, timely filing evidence."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.util.transform import secid_adjust


class FinancialReconciliationTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(dict(secid=920985, ts_code=['835985.BJ', '920985.BJ'],
                                      end_date=20250630, ann_date=20250829, update_flag='1',
                                      cash_ratio=[1.25, 1.5], fcfe=[100., 120.], fcff=100.))
        self.filing = pd.DataFrame(dict(secid=[920985], ts_code=920985, report_type='1', update_flag='1',
                                        end_date=20250630, ann_date='20250829', f_ann_date=20250829))
        self.cashflow = self.filing.assign(free_cashflow=100., c_recp_borrow=30., c_prepay_amt_borr=10.)
        self.balance = self.filing.assign(money_cap=100., trad_asset=5., notes_receiv=np.nan,
                                          accounts_receiv=15., oth_rcv_total=5., total_cur_liab=100.)

    def test_zecheng_historical_factor_and_current_listing_share_one_id(self):
        raw = pd.DataFrame({'ts_code': ['837821.BJ', '920821.BJ', '837822.BJ']})
        mapped = secid_adjust(raw, drop_old=False)
        self.assertEqual(mapped.secid.tolist(), [920821, 920821, 837822])
        self.assertEqual(mapped.ts_code.tolist(), ['837821.BJ', '920821.BJ', '837822.BJ'])

    def test_mapped_aliases_keep_original_source_and_match_fields_independently(self):
        codes = self.rows[['ts_code']].copy()
        mapped = secid_adjust(codes, drop_old=False)
        self.assertEqual(mapped.ts_code.tolist(), ['835985.BJ', '920985.BJ'])
        self.assertEqual(mapped.secid.tolist(), [920985, 920985])
        with (patch.object(fin.CF, 'get', return_value=self.cashflow),
              patch.object(fin.BS, 'get', return_value=self.balance)):
            for rows in (self.rows, self.rows.iloc[::-1], self.rows.assign(ts_code=920985)):
                for field, expected in [('cash_ratio', 1.25), ('fcfe', 120.)]:
                    actual = fin._select_pit_rows(rows, field, 20250829, 'indicator')
                    self.assertEqual(actual.iloc[0, 0], expected)
                    self.assertFalse(actual.attrs[fin._PIT_BLOCKED])
            preferred = self.rows.assign(update_flag=['99', '1'])
            self.assertEqual(fin._select_pit_rows(preferred, 'fcfe', 20250829, 'indicator').iloc[0, 0], 100.)

    def test_current_alias_fallback_needs_unique_report_and_agreed_net_financing(self):
        # Both aliases carry revised FCFF and FCFE but the same net borrowing.
        rows = self.rows.assign(fcff=[70., 101.], fcfe=[90., 121.])
        with patch.object(fin.CF, 'get', return_value=self.cashflow):
            for source in (rows, rows.iloc[::-1]):
                self.assertEqual(fin._select_pit_rows(source, 'fcfe', 20250829, 'indicator').iloc[0, 0], 121.)
            for ambiguous in (rows.assign(fcff=[73., 101.]), rows.assign(ts_code='920985.BJ')):
                self.assertTrue(fin._select_pit_rows(ambiguous, 'fcfe', 20250829, 'indicator').fcfe.isna().all())
            exact = rows.assign(fcff=[100., 101.], fcfe=[120., 121.])
            self.assertEqual(fin._select_pit_rows(exact, 'fcfe', 20250829, 'indicator').iloc[0, 0], 120.)

    def test_legacy_numeric_exchange_codes_and_zero_inventory(self):
        for secid, symbol in [(1, '000001.SZ'), (600001, '600001.SH')]:
            for before, after in [(secid, symbol), (symbol, secid)]:
                rows = self.rows.assign(secid=secid, ts_code=before, quick_ratio=[1.2, 1.5])
                balance = self.balance.assign(secid=secid, ts_code=after, total_cur_assets=120., inventories=np.nan)
                with patch.object(fin.BS, 'get', return_value=balance):
                    result = fin._select_pit_rows(rows, 'quick_ratio', 20250829, 'indicator')
                    self.assertEqual(result.iloc[0, 0], 1.2)
                with patch.object(fin.BS, 'get', return_value=balance.assign(total_cur_assets=np.nan)):
                    result = fin._select_pit_rows(rows, 'quick_ratio', 20250829, 'indicator')
                    self.assertTrue(result.quick_ratio.isna().all())

    def test_unverified_or_ambiguous_cash_flows_stay_blocked(self):
        flow = self.cashflow
        invalid = [flow.assign(f_ann_date=20250830), flow.assign(ann_date=20250828),
                   flow.assign(f_ann_date=20250828), flow.assign(report_type=2), flow.assign(end_date=20250331),
                   flow.assign(secid=920030), flow.assign(ts_code='920030.BJ'), flow.drop(columns='free_cashflow'),
                   flow.assign(free_cashflow=np.nan), flow.assign(free_cashflow=99.),
                   pd.concat([flow, flow.assign(c_recp_borrow=10.)])]
        for filing in invalid:
            with patch.object(fin.CF, 'get', return_value=filing):
                result = fin._select_pit_rows(self.rows, 'fcfe', 20250829, 'indicator')
                self.assertTrue(result.fcfe.isna().all())
                self.assertEqual(result.attrs[fin._PIT_BLOCKED], {(920985, 20250630)})
        with patch.object(fin.BS, 'get', return_value=self.balance.assign(total_cur_liab=0.)):
            self.assertTrue(fin._select_pit_rows(self.rows, 'cash_ratio', 20250829, 'indicator').isna().all().all())
        with patch.object(fin.CF, 'get', return_value=flow):
            rows = self.rows.assign(fcff=90.)
            self.assertTrue(fin._select_pit_rows(rows, 'fcfe', 20250829, 'indicator').fcfe.isna().all())

    def test_panel_tracks_cashflow_disclosure_and_restatement_only_when_visible(self):
        revised = self.cashflow.assign(f_ann_date=20260228, c_recp_borrow=10.)
        dates = pd.Index([20250829, 20260227, 20260228])
        with (patch.object(fin.INDI, 'gets', return_value=self.rows.set_index('end_date')),
              patch.object(fin.CF, 'get', return_value=pd.concat([revised, self.cashflow])),
              patch.object(fin, '_disclosure_dates', side_effect=lambda access, _: np.array(
                  [20250829, 20260228] if access is fin.CF else [20250829])),
              fin.financial_observation_cache()):
            panel = fin.FinData.latest_panel('indi@fcfe@acc', dates)
            self.assertEqual(panel[920985].tolist(), [120., 120., 100.])

    def test_tangible_assets_follow_actual_restated_equity_and_deductions(self):
        rows = self.rows.assign(tangible_asset=[150., 135.])
        original = self.balance.assign(total_hldr_eqy_exc_min_int=200., intan_assets=25., r_and_d=np.nan,
                                       goodwill=10., lt_amor_exp=5., defer_tax_assets=10.)
        revised = original.assign(f_ann_date=20260228, total_hldr_eqy_exc_min_int=190., defer_tax_assets=15.)
        with patch.object(fin.BS, 'get', return_value=pd.concat([original, revised])):
            for date, expected in [(20260227, 150.), (20260228, 135.)]:
                actual = fin._select_pit_rows(rows, 'tangible_asset', date, 'indicator')
                self.assertEqual(actual.iloc[0, 0], expected)

    def test_roic_requires_visible_unambiguous_opening_capital_and_tax(self):
        rows = self.rows.assign(roic=[8., 10.], invest_capital=120., ebit=10.)
        annual = self.rows.assign(ann_date='20250830', end_date=20241231, invest_capital=80.)
        income = self.filing.assign(total_profit=50., income_tax=10.)
        with (patch.object(fin.INDI, 'gets') as load,
              patch.object(fin.IS, 'get', return_value=income) as statement):
            load.side_effect = lambda dates, *args, **kwargs: (
                annual.set_index('end_date') if dates == [20241231] else rows.set_index('end_date')
            )
            def select(day):
                return fin.INDI.acc('roic', day, lastn=1).loc[(920985, 20250630), 'roic']

            self.assertTrue(pd.isna(select(20250829)))
            load.assert_any_call([20241231], 'indicator', rename_date_key='end_date')
            self.assertEqual(select(20250830), 8.)
            statement.return_value = income.assign(income_tax=-5.)
            self.assertEqual(select(20250830), 10.)
            annual = annual.assign(invest_capital=[80., 81.])
            self.assertTrue(pd.isna(select(20250830)))

    def test_income_fields_require_unique_matching_candidate(self):
        rows = self.rows.assign(eps=[.1, .2], gross_margin=[70., 80.],
                                profit_dedt=[9., 8.], extra_item=[1., 3.])
        income = self.filing.assign(basic_eps=.10004, revenue=100., oper_cost=20., n_income_attr_p=10.)
        with (patch.object(fin.IS, 'get', return_value=income),
              patch.object(fin.INDI, 'gets', return_value=rows.set_index('end_date'))):
            for field, expected in [('eps', .1), ('gross_margin', 80.), ('profit_dedt', 9.)]:
                value = fin.INDI.acc(field, 20250829, lastn=1)
                self.assertEqual(value.loc[(920985, 20250630), field], expected)
            ambiguous = rows.assign(extra_item=[1., 2.])
            result = fin._select_pit_rows(ambiguous, 'profit_dedt', 20250829, 'indicator')
            self.assertTrue(result.profit_dedt.isna().all())
