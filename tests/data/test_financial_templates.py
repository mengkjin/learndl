"""Exercise the vendor-template, original-filing and independent ratio checks."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin

__all__ = []


class TemplateTest(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame(dict(secid=2961, ts_code='002961.SZ', report_type='1', comp_type=['2', '7'],
                                      ann_date=20161209, f_ann_date=20161209, update_flag=1, end_date=20160630))
        self.balance = self.base.assign(total_assets=100., total_liab=75., total_hldr_eqy_inc_min_int=25.,
                                        total_hldr_eqy_exc_min_int=24., total_liab_hldr_eqy=100.,
                                        cash_reser_cb=65., inventories=[np.nan, 10.],
                                        oth_receiv=[np.nan, 2.], oth_payable=[np.nan, 1.])
        self.addCleanup(fin._last_candidates.cache_clear)

    def _select(self, raw: pd.DataFrame, field: str, indicator: pd.DataFrame | None = None,
                date: int | None = None) -> float:
        table = 'balance' if indicator is None else 'income'
        access = fin.BS if table == 'balance' else fin.IS
        day = date or int(raw.f_ann_date.iloc[0])
        with (patch.object(access, 'get', return_value=raw), patch.object(fin.INDI, 'get', return_value=indicator),
              patch.object(access, 'gets', return_value=raw.set_index('end_date')),
              patch.object(fin.Logger, 'warning')):
            prepared = fin._prepare_filings(access, (int(raw.end_date.iloc[0]),), table, field)
            result = fin._select_pit_rows(prepared, field, day, table)
            self.assertEqual(len(result), 1)
            return float(result[field].iloc[0])

    def test_only_structurally_complementary_balanced_futures_layout_can_supply_inventory(self):
        for frame in (self.balance, self.balance.iloc[::-1]):
            self.assertEqual(self._select(frame, 'inventories'), 10.)
        self.assertEqual(self._select(self.balance.assign(inventories=[np.nan, 0.]), 'inventories'), 0.)
        for frame in (self.balance.assign(total_assets=101.), self.balance.assign(total_liab=[75., 77.]),
                      self.balance.assign(oth_receiv=2.), self.balance.assign(report_type='5'),
                      self.balance.assign(inventories=[1., 10.]), self.balance.assign(inventories=[np.nan, 40.]),
                      self.balance.assign(comp_type=['2', '1']), self.balance.assign(ann_date=[20161208, 20161209])):
            self.assertTrue(np.isnan(self._select(frame, 'inventories')))
        with fin.prior_financial_selection():
            self.assertTrue(np.isnan(self._select(self.balance, 'inventories')))
        # A later blank wins even when the first disclosure was corroborated.
        later = self.balance.iloc[[1]].assign(f_ann_date=20170103, inventories=np.nan)
        self.assertTrue(np.isnan(self._select(pd.concat([self.balance, later]), 'inventories', date=20170103)))

    def test_cash_and_fixed_assets_require_matching_source_amounts(self):
        cash = self.balance.assign(comp_type=['1', '7'], money_cap=[50., np.nan], cash_reser_cb=[np.nan, 50.])
        self.assertEqual(self._select(cash, 'money_cap'), 50.)
        self.assertTrue(np.isnan(self._select(cash.assign(cash_reser_cb=51.), 'money_cap')))
        fixed = self.balance.assign(comp_type=['4', '1'], fix_assets=[10., np.nan], fix_assets_total=10.)
        self.assertEqual(self._select(fixed, 'fix_assets'), 10.)
        self.assertTrue(np.isnan(self._select(fixed.assign(fix_assets_total=11.), 'fix_assets')))

    def test_pre_revenue_zero_requires_unambiguous_same_day_operating_indicator(self):
        rows = self.base.assign(comp_type='1', total_revenue=[np.nan, 0.], revenue=np.nan,
                                ann_date=[20161209, 20161207], total_cogs=10., operate_profit=-9.,
                                total_profit=-8., n_income=-8.)
        indicator = rows.iloc[[0]].assign(op_income=-10.)
        self.assertEqual(self._select(rows, 'total_revenue', indicator), 0.)
        for evidence in (indicator.assign(op_income=-9.), indicator.assign(ann_date=20161210),
                         pd.concat([indicator, indicator.assign(op_income=-5.)])):
            self.assertTrue(np.isnan(self._select(rows, 'total_revenue', evidence)))
        self.assertTrue(np.isnan(self._select(rows.assign(revenue=1.), 'total_revenue', indicator)))

    def test_disclosed_expense_requires_both_ratios_and_an_existing_issuer_transition(self):
        rows = self.base.assign(secid=[874627, 920107], ts_code=['874627.BJ', '920107.BJ'],
                                end_date=20250930, ann_date=20260110, f_ann_date=20260110,
                                comp_type='1', total_revenue=100., total_cogs=90., operate_profit=10.,
                                total_profit=9., n_income=8., rd_exp=[5., np.nan],
                                admin_exp=4., sell_exp=2., fin_exp=1.)
        indicator = rows.iloc[[0]].assign(adminexp_of_gr=9., expense_of_sales=12.)
        with patch.object(fin.INFO, 'get_desc', return_value=pd.DataFrame()):
            self.assertEqual(self._select(rows, 'core_rd_exp', indicator), 5.)
            self.assertEqual(self._select(rows, 'rd_exp', indicator, date=20260817), 5.)
            for evidence in (indicator.assign(expense_of_sales=10.), indicator.assign(adminexp_of_gr=8.)):
                self.assertTrue(np.isnan(self._select(rows, 'rd_exp', evidence)))
            second = indicator.assign(secid=920107, ts_code='920107.BJ', adminexp_of_gr=12.)
            self.assertTrue(np.isnan(self._select(rows, 'rd_exp', pd.concat([indicator, second]))))
            other = rows.assign(ts_code=['874627.BJ', '920109.BJ'])
            self.assertTrue(np.isnan(self._select(other, 'rd_exp', indicator)))


class IndicatorEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(dict(secid=920985, ts_code=['835985.BJ', '920985.BJ'], ann_date=20250429,
                                      end_date=20250331, update_flag=1, invest_capital=[80., 120.],
                                      interestdebt=30., roic=[10., 9.6], ebit=[10., 12.]))
        self.annual = self.rows.iloc[[0]].assign(end_date=20241231, ann_date=20250428)
        self.balance = self.rows[['secid', 'ann_date', 'end_date', 'update_flag']].assign(
            ts_code='920985.BJ', report_type='1', comp_type='1', total_liab=50., total_assets=[100., 140.],
            total_hldr_eqy_inc_min_int=[50., 90.], f_ann_date=[20250429, 20251225])
        self.income = self.balance.assign(total_profit=8., income_tax=1.6, fin_exp_int_exp=[3., 5.], fin_exp_int_inc=1.)
        self.enterContext(patch.object(fin.INDI, 'gets', side_effect=lambda dates, *args, **kwargs: (
            self.annual if dates == [20241231] else self.rows).set_index('end_date')))
        self.enterContext(patch.object(fin.Logger, 'warning'))
        self.addCleanup(fin._last_candidates.cache_clear)

    def _select(self, field: str, day: int, rows: pd.DataFrame | None = None) -> float:
        with patch.object(fin.IS, 'get', return_value=self.income), patch.object(fin.BS, 'get', return_value=self.balance):
            frame = self.rows if rows is None else rows
            return float(fin._select_pit_rows(frame, field, day, 'indicator')[field].iloc[0])

    def test_mixed_ebit_checks_visible_net_interest_and_corrected_capital_together(self):
        self.assertEqual(self._select('roic', 20251224), 10.)
        self.assertEqual(self._select('roic', 20251225), 9.6)
        self.income = self.income.assign(fin_exp_int_exp=5.)
        self.assertTrue(np.isnan(self._select('roic', 20251224)))
        self.income = self.income.assign(fin_exp_int_inc=np.nan)
        self.assertTrue(np.isnan(self._select('roic', 20251225)))
        self.income = self.income.assign(fin_exp_int_inc=1.)
        self.income = pd.concat([self.income, self.income.iloc[[1]].assign(fin_exp_int_inc=3.)])
        self.assertTrue(np.isnan(self._select('roic', 20251225)))

    def test_original_consolidated_filing_expires_at_adjustment(self):
        self.rows = self.rows.assign(invest_capital=80., ebit=10., roic=[10., 12.5])
        self.income = self.income.assign(report_type=['5', '1'], income_tax=[1.6, 0.])
        self.assertEqual(self._select('roic', 20251224), 10.)
        self.assertEqual(self._select('roic', 20251225), 12.5)
        self.income = self.income.assign(report_type=['4', '1'])
        self.assertTrue(np.isnan(self._select('roic', 20251224)))
        self.rows = self.rows.assign(revenue_ps=[1.25, 1.5])
        self.balance = self.balance.assign(total_share=100.)
        self.income = self.income.assign(report_type=['5', '1'], revenue=[125., 150.])
        self.assertEqual(self._select('revenue_ps', 20251224), 1.25)
        self.assertEqual(self._select('revenue_ps', 20251225), 1.5)

    def test_receivable_details_only_when_subtotal_missing(self):
        self.rows = self.rows.assign(cash_ratio=[.75, .80])
        self.balance = self.balance.assign(money_cap=50., trad_asset=5., notes_receiv=5., accounts_receiv=10.,
                                           total_cur_liab=100., oth_rcv_total=[np.nan, 10.],
                                           oth_receiv=4., int_receiv=1., div_receiv=np.nan)
        self.assertEqual(self._select('cash_ratio', 20251224), .75)
        self.assertEqual(self._select('cash_ratio', 20251225), .80)
        with fin.prior_financial_selection():
            self.assertTrue(np.isnan(self._select('cash_ratio', 20251224)))
        self.balance = self.balance.assign(oth_rcv_total=6.)
        self.assertTrue(np.isnan(self._select('cash_ratio', 20251224)))
