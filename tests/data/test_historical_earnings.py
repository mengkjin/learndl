"""Verify historical pairs remain vendor choices at the original PIT boundary."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader.financial_reconciliation import corroborate_income

__all__ = []


class HistoricalEarningsTest(TestCase):
    def setUp(self):
        self.common = dict(secid=300796, ts_code='300796.SZ', end_date=20181231, report_type='1',
                           comp_type='1', update_flag='1', f_ann_date=20190930)
        self.rows = pd.DataFrame(dict(
            self.common, ann_date=20190930, vendor_ann_date=['20190930', '20190227'], _flag=1,
            ebit=[89508220.56, 90378463.85], ebitda=[111828907.77, 112699151.06],
            operate_profit=91792393.78, total_profit=92324806.62, n_income=81382478.07,
            total_revenue=465221707.76, revenue=465221707.76, n_income_attr_p=77952037.03,
            total_cogs=376542151.3, oper_cost=305365096.4, biz_tax_surchg=3541005.57,
            admin_exp=25183932.21, fin_exp=-2284173.22, sell_exp=15329507.45, rd_exp=28536539.6,
            assets_impair_loss=[870243.29, -870243.29]))
        self.cash = pd.DataFrame([dict(self.common, depr_fa_coga_dpba=21437848.4, amort_intang_assets=882838.81,
                                       lt_amort_deferred_exp=np.nan, prov_depr_assets=870243.29)])
        self.indicator = pd.DataFrame([dict(secid=300796, ts_code='300796.SZ', end_date=20181231,
                                            update_flag='1', ann_date='20190930', ebit=92253637.78,
                                            ebitda=114574324.99)])
        self.raw = self.rows.drop(columns=['_flag', 'ann_date']).rename(columns={'vendor_ann_date': 'ann_date'})
        self.archive = self.raw.iloc[[0]].assign(update_flag='0')
        self.income = pd.concat([self.raw, self.archive], ignore_index=True)

    def test_opposite_impairment_selects_one_original_row_only_on_actual_day(self):
        first = self.income
        later = first.iloc[[0]].assign(ann_date='20191010', f_ann_date=20191010, ebit=40., ebitda=44.)
        with (patch.object(fin.IS, 'gets', return_value=pd.concat([first, later]).set_index('end_date')),
              patch.object(fin.IS, 'get', return_value=first),
              patch.object(fin.CF, 'get', return_value=self.cash),
              patch.object(fin.INDI, 'get', return_value=self.indicator)):
            for field in ('ebit', 'ebitda'):
                filings = fin._prepare_filings(fin.IS, (20181231,), 'income', field)

                def result(day):
                    return fin._select_pit_rows(filings, field, day, 'income')

                self.assertTrue(result(20190929).empty)
                self.assertEqual(result(20190930)[field].tolist(), [first[field].iloc[0]])
                self.assertEqual(result(20191010)[field].tolist(), [later[field].iloc[0]])
                with fin.prior_financial_selection():
                    self.assertTrue(result(20190930)[field].isna().all())

    def test_costs_need_sign_disagreement_and_a_matching_pair(self):
        full = self.cash.assign(lt_amort_deferred_exp=0.)
        for field in ('ebit', 'ebitda'):
            for rows in (self.rows, self.rows.iloc[::-1]):
                self.assertEqual(corroborate_income(rows, field, full, income=self.income).index.tolist(), [0])
                self.assertEqual(len(corroborate_income(rows, field, full, prior=True, income=self.income)), 2)
            for rows in (self.rows.assign(rd_exp=np.nan), self.rows.assign(total_cogs=376542151.31),
                         self.rows.assign(assets_impair_loss=870243.29), self.rows.assign(_flag=99),
                         self.rows.assign(vendor_ann_date=[20190931, 20190227]),
                         self.rows.assign(ebitda=[112699151.06, 111828907.77])):
                self.assertEqual(len(corroborate_income(rows, field, full, income=self.income)), 2)
            reversed_loss = full.assign(prov_depr_assets=-870243.29)
            self.assertEqual(len(corroborate_income(self.rows, field, reversed_loss, income=self.income)), 2)

    def test_equal_spreads_and_correct_costs_cannot_validate_wrong_profit_levels(self):
        for field in ('ebit', 'ebitda'):
            for changed in (self.rows.assign(ebit=self.rows.ebit + 1, ebitda=self.rows.ebitda + 1),
                            self.rows.assign(ebit=self.rows.ebit[::-1].to_numpy(),
                                             ebitda=self.rows.ebitda[::-1].to_numpy())):
                top = changed.drop(columns=['_flag', 'ann_date']).rename(columns={'vendor_ann_date': 'ann_date'})
                income = pd.concat([top, self.archive], ignore_index=True)
                answer = corroborate_income(changed, field, self.cash, income=income, indicator=self.indicator)
                self.assertEqual(len(answer), 2)
            for previous in (self.archive.assign(total_cogs=1.), self.archive.assign(f_ann_date=20191001),
                             self.archive.assign(report_type='5'), self.archive.assign(ts_code='other')):
                income = pd.concat([self.raw, previous], ignore_index=True)
                check = corroborate_income(self.rows, field, self.cash, income=income, indicator=self.indicator)
                self.assertEqual(len(check), 2)

    def test_unique_monetary_identity_never_overrides_disagreeing_copy(self):
        rows = self.rows.assign(invest_income=100., fv_value_chg_gain=np.nan, forex_gain=np.nan,
                                fin_exp_int_exp=10., fin_exp_int_inc=7.)
        base = rows.operate_profit.iloc[0] + rows.fin_exp.iloc[0] - 100.
        cash = self.cash.assign(loss_disp_fiolta=rows.ebit.iloc[0] - base)
        match = corroborate_income(rows, 'ebit', cash, income=self.raw, indicator=self.indicator)
        self.assertEqual(match.index.tolist(), [0])
        invalid = pd.concat([self.raw, self.archive.assign(ebit=80., ebitda=22320767.21)])
        self.assertEqual(len(corroborate_income(rows, 'ebit', cash, income=invalid, indicator=self.indicator)), 2)

    def test_partial_spread_requires_independent_same_version(self):
        for other in (None, self.indicator.assign(ann_date='20191001'), self.indicator.assign(update_flag=99),
                      self.indicator.assign(ts_code='other'), self.indicator.assign(ebitda=114574325.),
                      pd.concat([self.indicator, self.indicator.assign(ebit=455.)])):
            self.assertEqual(len(corroborate_income(self.rows, 'ebit', self.cash, indicator=other, income=self.income)), 2)
        conflict = pd.concat([self.cash, self.cash.assign(lt_amort_deferred_exp=1.)])
        check = corroborate_income(self.rows, 'ebit', conflict, indicator=self.indicator, income=self.income)
        self.assertEqual(len(check), 2)

    def test_lanzhou_uses_combined_amortization_only_in_reviewed_disclosures(self):
        data = dict(secid=1227, ts_code='001227.SZ', comp_type='2', end_date=20161231, f_ann_date=20190328)
        rows = self.rows.assign(**data, ann_date=20190328, vendor_ann_date=['20170428', '20190328'],
                                ebit=[2692037909.95, 3935149245.76], ebitda=[3013196960.91, 4256308296.72],
                                operate_profit=2756481948.27, assets_impair_loss=1173751478.56,
                                other_bus_cost=4915818.93)
        cash = self.cash.assign(**data, depr_fa_coga_dpba=180847438.65, amort_intang_assets=140311612.31,
                                prov_depr_assets=1173751478.56)
        for field in ('ebit', 'ebitda'):
            self.assertEqual(corroborate_income(rows, field, cash).index.tolist(), [1])
            for altered in (cash.assign(prov_depr_assets=0.), cash.assign(lt_amort_deferred_exp=1.),
                            cash.assign(amort_intang_assets=np.nan)):
                self.assertEqual(len(corroborate_income(rows, field, altered)), 2)
            self.assertEqual(len(corroborate_income(rows.assign(ann_date=20190329), field,
                                                    cash.assign(f_ann_date=20190329))), 2)

    def test_qilu_q1_ebit_requires_both_filing_copies_and_does_not_impute_ebitda(self):
        data = dict(secid=601665, ts_code='601665.SH', comp_type='2', end_date=20160331, f_ann_date=20170428)
        rows = self.rows.assign(**data, ann_date=20170428, vendor_ann_date=['20170428', '20170427'],
                                ebit=[np.nan, 583408106.], ebitda=np.nan, operate_profit=627875952.,
                                invest_income=29661745., fv_value_chg_gain=12738221., forex_gain=2067880.)
        cash = pd.DataFrame(dict(data, ann_date=['20170427', '20170428'], update_flag='1', report_type='1',
                                 n_cashflow_act=2593515519., n_cashflow_inv_act=-6182550962.,
                                 n_cash_flows_fnc_act=2369761780.))
        chosen = corroborate_income(rows, 'ebit', cash)
        self.assertEqual(chosen.ebit.tolist(), [583408106.])
        self.assertTrue(chosen.ebitda.isna().all())
        for altered in (cash.iloc[[0]], cash.assign(n_cashflow_act=[1., 2.])):
            self.assertEqual(len(corroborate_income(rows, 'ebit', altered)), 2)
        self.assertEqual(len(corroborate_income(rows.assign(forex_gain=0.), 'ebit', cash)), 2)
        self.assertEqual(len(corroborate_income(rows.assign(ebitda=[np.nan, 5.]), 'ebit', cash)), 2)

    def test_bj_alias_pair_needs_the_active_issuer_and_two_independent_spreads(self):
        data = dict(secid=920682, ts_code=['834682.BJ', '920682.BJ'], end_date=20170630, f_ann_date=20170829)
        rows = self.rows.assign(**data, ann_date=20170829, vendor_ann_date=20170829, ebit=[np.nan, 43732043.33],
                                ebitda=[np.nan, 55813212.94])
        cash = pd.concat([self.cash, self.cash], ignore_index=True).assign(
            **data, ann_date=20170829, depr_fa_coga_dpba=11210732.15, amort_intang_assets=870437.46)
        indicator = self.indicator.assign(secid=920682, ts_code='834682.BJ', ann_date=20170829,
                                          end_date=20170630, ebit=43883513.16, ebitda=55964682.77)
        for field in ('ebit', 'ebitda'):
            resolved = corroborate_income(rows, field, cash, indicator=indicator)
            self.assertEqual(resolved.index.tolist(), [1])
            self.assertEqual(len(corroborate_income(rows, field, cash)), 2)
            self.assertEqual(len(corroborate_income(rows, field, cash.iloc[[1]], indicator=indicator)), 2)
            self.assertEqual(len(corroborate_income(rows, field, cash, indicator=indicator.assign(ebit=1.))), 2)
            invalid = rows.assign(ts_code=['835670.BJ', '920682.BJ'])
            other = cash.assign(ts_code=invalid.ts_code)
            self.assertEqual(len(corroborate_income(invalid, field, other, indicator=indicator)), 2)

    def test_specialist_template_omission_needs_same_four_components(self):
        data = dict(secid=600927, ts_code='600927.SH', comp_type=['1', '7'], end_date=20260630,
                    f_ann_date=20260826, ann_date=20260826)
        rows = self.rows.assign(**data, vendor_ann_date=20260826, ebit=[5., np.nan], ebitda=[15., np.nan])
        cash = pd.concat([self.cash, self.cash], ignore_index=True).assign(
            **data, depr_fa_coga_dpba=4., amort_intang_assets=3., lt_amort_deferred_exp=1., use_right_asset_dep=2.)
        for field in ('ebit', 'ebitda'):
            self.assertEqual(corroborate_income(rows, field, cash).index.tolist(), [0])
            for other in (cash.assign(use_right_asset_dep=np.nan), cash.assign(lt_amort_deferred_exp=[1., 2.]),
                          cash.iloc[[1]], cash.assign(ann_date=20260827)):
                self.assertEqual(len(corroborate_income(rows, field, other)), 2)
            self.assertEqual(len(corroborate_income(rows.assign(total_profit=[1., 2.]), field, cash)), 2)
