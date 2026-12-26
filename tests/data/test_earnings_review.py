"""Verify disputed vendor rows and project-calculated profits across disclosure boundaries."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader.financial_reconciliation import DEPRECIATION, corroborate_income
from src.data.loader.financial_review import review_disclosure

__all__ = []


class EarningsReviewTest(TestCase):
    def setUp(self):
        # These fixtures supply the entire historical universe for the period.
        self.enterContext(fin.financial_replay_v2_inputs())
        self.common = dict(secid=688135, ts_code='688135.SH', end_date=20200630, report_type='1',
                           comp_type='1', update_flag='1', f_ann_date=20201022)
        self.filing = dict(self.common, total_profit=30821372.01, fin_exp_int_exp=1844459.39,
                           operate_profit=30898844.39, n_income=26000000., total_revenue=120000000.)
        self.cash = pd.DataFrame([dict(self.common, depr_fa_coga_dpba=24569371.71,
                                       amort_intang_assets=325950.67, lt_amort_deferred_exp=6106476.10)])
        self.group = pd.DataFrame([dict(self.filing, ann_date=20201022, _flag=1, ebit=x, ebitda=y)
                                   for x, y in [(31084727.43, 62086525.91), (32662836.29, 63664634.77)]])

    def test_calculated_fields_observe_each_publication_and_do_not_use_vendor_earnings(self):
        data = pd.DataFrame([dict(self.filing, ebit=1.), dict(self.filing, f_ann_date=20201024,
                                                               fin_exp_int_exp=100.)])
        with (patch.object(fin.IS, 'get', return_value=data),
              patch.object(fin.CF, 'get', return_value=self.cash)):
            def at(day, field='computed_ebitda', period=20200630):
                return fin._computed_earnings_at(day, (period,), field)[field]

            self.assertTrue(at(20201021).empty)
            self.assertTrue(at(20201022, period=20180630).empty)
            self.assertAlmostEqual(at(20201022, 'computed_ebit').iloc[0], 32665831.40)
            self.assertAlmostEqual(at(20201022).iloc[0], 63667629.88)
            self.assertTrue(pd.isna(at(20201024).iloc[0]))
            self.assertAlmostEqual(at(20201024, 'computed_ebit').iloc[0], 30821472.01)
            with patch.object(fin.CF, 'get', return_value=self.cash.assign(use_right_asset_dep=50.)):
                self.assertAlmostEqual(at(20201022).iloc[0], 63667679.88)
            with patch.object(fin.CF, 'get', return_value=self.cash.assign(amort_intang_assets=np.nan)):
                self.assertTrue(pd.isna(at(20201022).iloc[0]))
            for column, value in [('comp_type', '2'), ('report_type', '6')]:
                with patch.object(fin.IS, 'get', return_value=data.assign(**{column: value})):
                    self.assertTrue(at(20201022).empty)

    def test_missing_partition_is_unavailable(self):
        with patch.object(fin.IS, 'get', return_value=pd.DataFrame([self.filing])), \
                patch.object(fin.CF, 'get', return_value=pd.DataFrame()):
            result = fin._computed_earnings_at(20201022, (20200630,), 'computed_ebitda')
            self.assertTrue(pd.isna(result.computed_ebitda.iloc[0]))
        with patch.object(fin.IS, 'get', return_value=pd.DataFrame()), \
                patch.object(fin.CF, 'get', return_value=self.cash):
            for field in ('computed_ebit', 'computed_ebitda'):
                self.assertTrue(fin._computed_earnings_at(20201022, (20200630,), field).empty)

    def test_disputed_interest_remains_blocked_and_warns(self):
        data = pd.DataFrame([self.filing, dict(self.filing, fin_exp_int_exp=np.nan)])
        with patch.object(fin.IS, 'get', return_value=data), patch.object(fin, '_warn_pit_conflict') as warning:
            result = fin._computed_earnings_at(20201022, (20200630,), 'computed_ebit')
            self.assertTrue(result.isna().all().all())
            self.assertEqual(warning.call_args.args[:2], ('income', 'fin_exp_int_exp'))

    def test_no_selection_when_both_pairs_reconcile_or_evidence_differs(self):
        self.assertEqual(len(corroborate_income(self.group, 'ebit', self.cash)), 2)
        group = self.group.copy()
        group.loc[1, 'ebitda'] = 63664639.77
        self.assertEqual(len(corroborate_income(group, 'ebitda', self.cash)), 1)
        for evidence in (self.cash.assign(f_ann_date=20201023), self.cash.assign(ts_code='other'),
                         self.cash.assign(report_type='6'), self.cash.assign(lt_amort_deferred_exp=np.nan),
                         pd.concat([self.cash, self.cash.assign(lt_amort_deferred_exp=0.)])):
            self.assertEqual(len(corroborate_income(group, 'ebit', evidence)), 2)
        for field, value in [('operate_profit', 3.), ('report_type', '6'), ('_flag', 99)]:
            altered = group.copy()
            altered.loc[0, field] = value
            self.assertEqual(len(corroborate_income(altered, 'ebit', self.cash)), 2)

    def test_raw_pairs_are_never_cross_joined_and_ambiguous_ttm_stays_blocked(self):
        with patch.object(fin.CF, 'get', return_value=self.cash), patch.object(fin, '_warn_pit_conflict') as warn:
            swapped = self.group.assign(ebitda=self.group.ebitda[::-1].to_numpy())
            result = fin._select_pit_rows(swapped, 'ebit', 20201022, 'income')
            self.assertTrue(pd.isna(result.ebit.iloc[0]))
            self.assertTrue(fin._pit_block_mask(result, result).all())
            warn.assert_called_once()
            sparse = self.group.copy()
            sparse.loc[0, ['ebit', 'ebitda']] = np.nan
            result = fin._select_pit_rows(sparse, 'ebit', 20201022, 'income')
            self.assertEqual(result.ebit.iloc[0], 32662836.29)

    def test_lease_witness_must_select_one_original_pair(self):
        rows = self.group.assign(ebit=[40559071.39, 40559071.39], ebitda=[55206390.44, np.nan])
        cash = self.cash.assign(depr_fa_coga_dpba=6502365.20, amort_intang_assets=3538123.95,
                                lt_amort_deferred_exp=2742610.18, use_right_asset_dep=1864219.72)
        self.assertEqual(corroborate_income(rows, 'ebitda', cash).ebitda.tolist(), [55206390.44])
        both = rows.assign(ebitda=[55206390.44, 53342170.72])
        self.assertEqual(len(corroborate_income(both, 'ebitda', cash)), 2)
        for invalid in [cash.assign(use_right_asset_dep=-1.), cash.assign(f_ann_date=20201023),
                        cash.assign(lt_amort_deferred_exp=np.nan),
                        pd.concat([cash, cash.assign(use_right_asset_dep=np.nan)])]:
            self.assertEqual(len(corroborate_income(rows, 'ebitda', invalid)), 2)
        with patch.object(fin.CF, 'get', return_value=cash):
            self.assertTrue(fin._select_pit_rows(rows, 'ebitda', 20201021, 'income').empty)
            actual = fin._select_pit_rows(rows, 'ebitda', 20201022, 'income')
            self.assertEqual(actual.ebitda.tolist(), [55206390.44])

    def test_dual_bank_batch_does_not_accept_a_standalone_ebit(self):
        rows = self.group.assign(secid=601187, ts_code='601187.SH', comp_type='2', ann_date=20200908,
                                 operate_profit=923649027.34, other_bus_cost=835166.46,
                                 assets_impair_loss=np.nan, ebit=[243785793.3, 924484193.8],
                                 ebitda=[336670434.9, 924484193.8])
        self.assertEqual(len(corroborate_income(rows, 'ebit', pd.DataFrame())), 2)
        cash = self.cash.assign(secid=601187, ts_code='601187.SH', comp_type='2', f_ann_date=20200908,
                                depr_fa_coga_dpba=90000000., amort_intang_assets=2800000.,
                                lt_amort_deferred_exp=84641.6)
        for field in ('ebit', 'ebitda'):
            self.assertEqual(corroborate_income(rows, field, cash).index.tolist(), [0])

    def test_review_follows_original_issuer_and_preserves_both_rows(self):
        raw = pd.DataFrame([dict(self.filing, secid=code, ts_code=ticker, ebit=value, ebitda=np.nan,
                                 end_date=20210930, f_ann_date=20211029, ann_date=20211029)
                            for code, ticker, value in [(832317, '832317.BJ', np.nan),
                                                        (688287, '688287.SH', 66416813.04)]])
        with (patch.object(fin.IS, 'get', return_value=raw),
              patch.object(fin.IS, 'gets', return_value=raw.set_index('end_date')),
              patch.object(fin.CF, 'get', return_value=pd.DataFrame()),
              patch.object(fin.INFO, 'get_desc', return_value=pd.DataFrame()),
              patch.object(fin, '_warn_pit_conflict')):
            # Keep the issuer mapping active while replaying the unresolved originals.
            assert fin.IS.supplements is not None
            with patch.object(fin.IS.supplements, 'field_rows', return_value=pd.DataFrame()):
                previous = review_disclosure('income', 'ebit', 688287, 20210930, 20211029)
            result = review_disclosure('income', 'ebit', 688287, 20210930, 20211029)
        self.assertEqual(previous['status'], 'blocked')
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(previous['rows'], result['rows'])
        self.assertIsInstance(result['rows'], list)
        rows = result['rows']
        assert isinstance(rows, list)
        self.assertEqual([row['ebit'] for row in rows], [None, 66416813.04])
        pit = result['pit']
        assert isinstance(pit, dict)
        self.assertEqual(pit['20211028']['values'], {})
        self.assertEqual(pit['20211029']['secid'], 832317)
        for day in ('20211029', '20220524', '20220525'):
            self.assertEqual(pit[day]['values'], {'ebit': 66416813.04})
        self.assertEqual(pit['20220524']['secid'], 832317)
        self.assertEqual(pit['20220525']['secid'], 688287)

    def test_review_retains_only_original_same_day_supporting_rows(self):
        raw = self.group.drop(columns=['_flag'])
        cash = pd.concat([self.cash.assign(use_right_asset_dep=20.), self.cash.assign(update_flag='99'),
                          self.cash.assign(f_ann_date=20201023)])
        with (patch.object(fin.IS, 'get', return_value=raw),
              patch.object(fin.IS, 'gets', return_value=raw.set_index('end_date')),
              patch.object(fin.CF, 'get', return_value=cash), patch.object(fin, '_warn_pit_conflict')):
            result = review_disclosure('income', 'ebitda', int(raw.secid.iloc[0]), 20200630, 20201022)
        witnesses = result['cashflow_rows']
        assert isinstance(witnesses, list)
        self.assertEqual(len(witnesses), 1)
        self.assertEqual(witnesses[0]['use_right_asset_dep'], 20.)

    def test_pre_2018_pair_uses_the_same_disclosure_without_changing_computed_history(self):
        rows = self.group.assign(end_date=20161231, ann_date=20170505,
                                 ebit=[np.nan, 32662836.29], ebitda=[np.nan, 63664634.77])
        cash = self.cash.assign(end_date=20161231, f_ann_date=20170505)
        with patch.object(fin.CF, 'get', return_value=cash):
            for field in ('ebit', 'ebitda'):
                self.assertTrue(fin._select_pit_rows(rows, field, 20170504, 'income').empty)
                result = fin._select_pit_rows(rows, field, 20170505, 'income')
                self.assertEqual(result[field].iloc[0], rows[field].iloc[1])
                with fin.frozen_financial_replay():
                    old = fin._select_pit_rows(rows, field, 20170505, 'income')
                    self.assertTrue(fin._pit_block_mask(old, old).iloc[0])
        for invalid in (cash.assign(f_ann_date=20170506), cash.assign(amort_intang_assets=np.nan),
                        cash.assign(ts_code='688136.SH'), cash.assign(comp_type='2')):
            self.assertEqual(len(corroborate_income(rows, 'ebit', invalid)), 2)
        both = self.group.assign(end_date=20161231, ann_date=20170505)
        self.assertEqual(len(corroborate_income(both, 'ebit', cash)), 2)

    def test_bank_candidate_needs_an_exact_unique_witness(self):
        bank = self.group.assign(secid=601665, ts_code='601665.SH', comp_type='2', operate_profit=2671265000., other_bus_cost=9966000.,
                                 assets_impair_loss=np.nan, ebit=[1602647000., 2681231000.],
                                 ebitda=[1769111000., 2847695000.])
        evidence = self.cash.assign(secid=601665, ts_code='601665.SH', comp_type='2', **dict(zip(DEPRECIATION, [101654000., 22496000., 42314000.])))
        match = corroborate_income(bank, 'ebitda', evidence)
        self.assertEqual(match.ebitda.tolist(), [2847695000.])
        self.assertEqual(len(corroborate_income(bank.assign(other_bus_cost=1.), 'ebit', evidence)), 2)
        self.assertEqual(len(corroborate_income(bank, 'ebitda', pd.DataFrame())), 2)

        self.assertEqual(len(corroborate_income(bank.assign(secid=600927), 'ebit', pd.DataFrame())), 2)
        annual = bank.assign(end_date=20201231, operate_profit=2848983000., other_bus_cost=9924000.,
                             ebit=[1968257000., 2865525000.], ebitda=[2169524000., 3066792000.])
        cash = evidence.assign(end_date=20201231, prov_depr_assets=6618000.,
                               **dict(zip(DEPRECIATION, [108510000., 42279000., 50478000.])))
        self.assertEqual(corroborate_income(annual, 'ebitda', cash).ebitda.tolist(), [3066792000.])
        self.assertEqual(len(corroborate_income(annual, 'ebit', cash.assign(prov_depr_assets=3.))), 2)
        both = annual.assign(ebit=[2858907000., 2865525000.], ebitda=[3060174000., 3066792000.])
        self.assertEqual(len(corroborate_income(both, 'ebit', cash)), 2)
        mixed = annual.assign(assets_impair_loss=[6618000., np.nan], ann_date=20210507)
        evidence = cash.assign(f_ann_date=20210507)
        for group in (mixed, mixed.iloc[::-1]):
            for field in ('ebit', 'ebitda'):
                match = corroborate_income(group, field, evidence)
                self.assertEqual(match[['ebit', 'ebitda']].values.tolist(), [[2865525000., 3066792000.]])
                self.assertEqual(len(corroborate_income(group, field, evidence, frozen=True)), 2)
                for invalid in (cash, evidence.assign(prov_depr_assets=1.), evidence.assign(prov_depr_assets=np.nan),
                                evidence.assign(amort_intang_assets=None), evidence.assign(ts_code='601963.SH')):
                    self.assertEqual(len(corroborate_income(group, field, invalid)), 2)
        rival = mixed.assign(ebit=[2858907000., 2865525000.], ebitda=[3060174000., 3066792000.])
        self.assertEqual(len(corroborate_income(rival, 'ebit', evidence)), 2)
        conflicting = mixed.assign(assets_impair_loss=[6618000., 5500000.])
        self.assertEqual(len(corroborate_income(conflicting, 'ebit', evidence)), 2)
        reversal = mixed.assign(secid=601963, ts_code='601963.SH', ann_date=20201222, end_date=20191231,
                                operate_profit=5600162000., other_bus_cost=1717000., assets_impair_loss=[np.nan, -900000.],
                                ebit=[5600979000., 3792008000.], ebitda=[5832926000., 4065505000.])
        cash = evidence.assign(secid=601963, ts_code='601963.SH', f_ann_date=20201222, end_date=20191231,
                               prov_depr_assets=-900000., **dict(zip(DEPRECIATION, [169042000., 53373000., 9532000.])))
        for frozen in (True, False):
            resolved = corroborate_income(reversal, 'ebit', cash, frozen=frozen)
            self.assertEqual(resolved.ebit.tolist(), [5600979000.])

    def test_research_expense_needs_both_ratios_from_same_filing(self):
        rows = self.group.assign(admin_exp=39808387.31, sell_exp=64873075.68, fin_exp=931269.37,
                                 total_revenue=298499666.1, core_rd_exp=[78355763.92, np.nan])
        indicator = pd.DataFrame([dict(self.common, ann_date=20201022, adminexp_of_gr=39.586,
                                       expense_of_sales=61.6311)])
        self.assertEqual(corroborate_income(rows, 'core_rd_exp', indicator).core_rd_exp.tolist(), [78355763.92])
        self.assertEqual(len(corroborate_income(rows, 'core_rd_exp', indicator.assign(expense_of_sales=62.))), 2)
        self.assertEqual(len(corroborate_income(rows, 'core_rd_exp', indicator.assign(ann_date=20201023))), 2)

    def test_cip_original_disclosure_and_vendor_reissues(self):
        for period, day, amount, total in [(20171231, 20180428, 321438659.02, 336005445.79),
                                          (20181231, 20190411, 363385970.73, 398347978.41)]:
            raw = pd.DataFrame([dict(secid=920819, end_date=period, f_ann_date=date, update_flag=1,
                                     cip=total, cip_total=total) for date in (20200428, 20200707)]).set_index('end_date')
            with patch.object(fin.BS, 'gets', return_value=raw):
                key = (920819, period)
                self.assertNotIn(key, fin.BS.acc('cip', day - 1, 12).index)
                for asof in (day, 20200428, 20200707):
                    self.assertEqual(fin.BS.acc('cip', asof, 12).at[key, 'cip'], amount)
                self.assertEqual(fin.BS.acc('cip_total', 20200707, 12).at[key, 'cip_total'], total)

    def test_cash_ratio_uses_original_then_corrected_denominator(self):
        raw = pd.DataFrame([dict(secid=secid, end_date=20220331, ann_date=day, update_flag=1,
                                 cash_ratio=ratio)
                            for secid, day, values in ((920195, 20220430, [1.0729, 1.1155]),
                                                       (920809, 20220429, [0.5406, 0.7962]))
                            for ratio in values]).set_index('end_date')
        with patch.object(fin.INDI, 'gets', return_value=raw):
            def ratio(secid, day):
                return fin.INDI.acc('cash_ratio', day, 4).cash_ratio.get((secid, 20220331))

            self.assertIsNone(ratio(920195, 20220429))
            self.assertEqual(ratio(920195, 20220430), 1.0747)
            self.assertEqual(ratio(920195, 20220602), 1.0747)
            self.assertEqual(ratio(920195, 20220603), 1.0729)
            self.assertIsNone(ratio(920809, 20220428))
            self.assertEqual(ratio(920809, 20220429), 0.5406)

    def test_opening_capital_disambiguates_roic_only_after_publication(self):
        for secid, code, day, capital, other, profit, tax, ebit, closing, result, alternate in (
            (920489, '430489.BJ', 20220421, 640550654.50, 639806466.37, 20763820.76,
             3071359.19, 21711398.71, 648439125.35, 2.8704, 2.8721),
            (920670, '835670.BJ', 20220423, 257639671.42, 253594276.34, -5519113.05,
             17214.43, -5866015.13, 253247565.26, -2.3036, -2.322),
        ):
            annual = pd.DataFrame(dict(secid=secid, end_date=20211231, ts_code=code, ann_date=day,
                                       update_flag=1, invest_capital=[capital, other])).set_index('end_date')
            income = pd.DataFrame([dict(secid=secid, ts_code=code, ann_date=20220429, f_ann_date=20220429,
                                        update_flag=1, report_type=1, total_profit=profit, income_tax=tax)])
            candidates = pd.DataFrame(dict(secid=secid, end_date=20220331, ts_code=code, ann_date=20220429,
                                           update_flag=1, invest_capital=closing, ebit=ebit, roic=[alternate, result]))
            with patch.object(fin.INDI, 'gets', return_value=annual), patch.object(fin.IS, 'get', return_value=income):
                key = (secid, 20211231)
                self.assertNotIn(key, fin.INDI.acc('invest_capital', day - 1, 4).index)
                self.assertEqual(fin.INDI.acc('invest_capital', day, 4).at[key, 'invest_capital'], capital)
                selected = fin._select_pit_rows(candidates, 'roic', 20220429, 'indicator')
                self.assertEqual(selected.roic.iloc[0], result)
