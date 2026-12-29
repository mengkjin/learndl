"""Regressions for cash flow reconciliation and point-in-time selection."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader.financial_supplements import FinancialSupplements
from src.data.loader.free_cash_flow import free_cash_flow
from src.proj import PATH

__all__ = []


class FreeCashFlowTest(unittest.TestCase):
    def setUp(self):
        self.cash = pd.DataFrame({
            'ann_date': 20241030,
            'n_cashflow_act': 100.,
            'c_pay_acq_const_fiolta': 20.,
            'stot_cash_in_fnc_act': 25.,
            'stot_cashout_fnc_act': 50.,
            'n_cash_flows_fnc_act': -25.,
            'n_cashflow_inv_act': -20.,
            'n_incr_cash_cash_equ': 55.,
            'c_cash_equ_beg_period': 45.,
            'c_cash_equ_end_period': 100.,
            'c_recp_borrow': 20.,
            'proc_issue_bonds': 5.,
            'c_prepay_amt_borr': 30.,
            'c_pay_dist_dpcp_int_exp': 20.,
        }, index=[1])
        self.income = pd.DataFrame(dict(ann_date=20241030, fin_exp_int_exp=10., total_profit=50., income_tax=10.),
                                   index=[1])

    def test_disclosed_interest_and_bonds(self):
        values = free_cash_flow(self.cash, self.income)
        self.assertEqual(values.loc[1].to_dict(), dict(fcf=80., fcff=78., fcfe=65.))
        self.assertTrue(pd.isna(free_cash_flow(self.cash, self.income.assign(ann_date=20241031)).at[1, 'fcfe']))
        self.assertTrue(pd.isna(free_cash_flow(self.cash, self.income.assign(fin_exp_int_exp=np.nan)).at[1, 'fcfe']))
        self.assertTrue(pd.isna(free_cash_flow(self.cash, self.income.assign(income_tax=51.)).at[1, 'fcff']))

    def test_inventisbio_applies_reviewed_interest_and_tax_at_disclosure(self):
        # Keep the original single-issuer fixture independent of other published statements.
        self.enterContext(fin.financial_replay_v2_inputs())
        period, disclosed, secid = 20210331, 20220706, 688382
        filing = dict(secid=secid, ts_code='688382.SH', update_flag='1', report_type='1', comp_type='1',
                      f_ann_date=disclosed)
        income = pd.DataFrame([dict(filing, ann_date=day, fin_exp_int_exp=amount,
                                    total_profit=-66896446.99, income_tax=np.nan)
                               for day, amount in [(20220624, 317256.21), (disclosed, -317256.21)]])
        cash = pd.DataFrame([dict(filing, n_cashflow_act=-69725301.41, c_pay_acq_const_fiolta=9750570.07,
                                  n_cashflow_inv_act=-9750570.07, n_cash_flows_fnc_act=-2377698.74,
                                  oth_cashpay_ral_fnc_act=2377698.74, stot_cashout_fnc_act=2377698.74,
                                  eff_fx_flu_cash=4403683.47, n_incr_cash_cash_equ=-77449886.75,
                                  c_cash_equ_beg_period=1031926198.11, c_cash_equ_end_period=954476311.36)])
        with (patch.object(fin.CF, 'get', return_value=cash),
              patch.object(fin.IS, 'get', return_value=income),
              patch.object(fin.IS, 'gets', return_value=income.assign(end_date=period).set_index('end_date')),
              patch.object(fin, '_warn_pit_conflict') as warn,
              fin.financial_observation_cache()):
            self.assertTrue(fin._free_cash_flow_at(20220705, (period,)).empty)
            result = fin._free_cash_flow_at(disclosed, (period,))
            self.assertEqual(result.index.tolist(), [(secid, period)])
            np.testing.assert_allclose(result[['fcff', 'fcfe']].to_numpy(), [[-79475871.48, -79793127.69]],
                                       atol=.005, rtol=0)
            for field, value in [('fin_exp_int_exp', 317256.21), ('income_tax', 0.)]:
                self.assertTrue(fin.IS.acc(field, 20220705, 8).empty)
                self.assertEqual(fin.IS.acc(field, disclosed, 8).at[(secid, period), field], value)
            warn.assert_not_called()

    def _snapshot(self, cash, income, supplements=None, date=20241030) -> pd.Series:
        def statement(frame):
            return frame.rename(columns={'ann_date': 'f_ann_date'}).assign(
                secid=1, update_flag='1', ts_code='000001.SZ', comp_type='1', report_type='1')

        with (patch.object(fin.CF, 'get', return_value=statement(cash)),
              patch.object(fin.IS, 'get', return_value=statement(income)),
              patch.object(fin.FDataAccess, 'supplements', supplements)):
            result = fin._free_cash_period(20240930, date)
            self.assertEqual(result.index.tolist(), [(1, 20240930)])
            return result.iloc[0]

    def test_sparse_interest_requires_matching_income_evidence(self):
        income = self.income.assign(revenue=250., fin_exp=8., n_income=40.)
        sparse = income.assign(fin_exp_int_exp=np.nan)
        with patch.object(fin, '_warn_pit_conflict') as warn:
            for variants in ([income, sparse], [sparse, income]):
                result = self._snapshot(self.cash, pd.concat(variants))
                self.assertEqual(result.to_dict(), dict(fcf=80., fcff=78., fcfe=65.))
            warn.assert_not_called()
            for other in (sparse.assign(revenue=249.), sparse.assign(n_income=np.nan),
                          sparse.assign(fin_exp=7.), income.assign(fin_exp_int_exp=-10.)):
                result = self._snapshot(self.cash, pd.concat([income, other]))
                self.assertEqual(result.fcf, 80.)
                self.assertTrue(pd.isna(result.fcff) and pd.isna(result.fcfe))
            warn.assert_called_with('income', 'fin_exp_int_exp', 1, 20240930, 20241030, ('-10.0', '10.0'))
            later = sparse.assign(ann_date=20241031)
            self.assertTrue(pd.isna(self._snapshot(self.cash, pd.concat([income, later]), date=20241031).fcfe))

    def test_reconcile_zero_only_after_cash_checks_and_block_only_dependents(self):
        cash = self.cash.assign(c_recp_cap_contrib=0.)
        blank = cash.assign(c_recp_cap_contrib=np.nan)
        with patch.object(fin, '_warn_pit_conflict') as warn:
            for variants in ([cash, blank], [blank, cash]):
                self.assertEqual(self._snapshot(pd.concat(variants), self.income).fcfe, 65.)
            warn.assert_not_called()
            for variants in (pd.concat([cash, blank]).assign(c_cash_equ_end_period=99.),
                             pd.concat([cash, cash.assign(c_recp_cap_contrib=3.)])):
                result = self._snapshot(variants, self.income)
                self.assertEqual((result.fcf, result.fcff), (80., 78.))
                self.assertTrue(pd.isna(result.fcfe))
            self.assertEqual(warn.call_count, 2)
            tax = pd.concat([self.income, self.income.assign(income_tax=11.)])
            result = self._snapshot(cash, tax)
            self.assertTrue(pd.isna(result.fcff))
            self.assertEqual(result.fcfe, 65.)

    def test_reviewed_fields_follow_filing_dates_and_withdrawals_cannot_be_zero(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for table, field, value in [('income', 'fin_exp_int_exp', 12.), ('cashflow', 'c_recp_cap_contrib', 'withdrawn')]:
                PATH.dump_json({
                    'scope': {'secid': 1, 'end_date': 20240930, 'ann_date': 20241030},
                    'source': 'reviewed filing',
                    'fields': {field: {'value': value, 'vendor_ann_dates': [20241029]}},
                }, root / table / '1.json')
            supp = FinancialSupplements(root, {'income': 'f_ann_date', 'cashflow': 'f_ann_date'})
            cash = self.cash.assign(c_recp_cap_contrib=0.)
            def versions(frame):
                return pd.concat([frame.assign(ann_date=d) for d in [20241029, 20241030, 20241031]])

            before, current, after = [self._snapshot(versions(cash), versions(self.income), supp, d)
                                      for d in (20241029, 20241030, 20241031)]
            self.assertTrue(pd.isna(before.fcff) and pd.isna(before.fcfe))
            self.assertEqual(current.fcff, 77.6)
            self.assertTrue(pd.isna(current.fcfe))
            self.assertEqual(after.to_dict(), dict(fcf=80., fcff=78., fcfe=65.))

    def test_one_sided_empty_financing_requires_two_reconciliations(self):
        one_side = self.cash.assign(stot_cash_in_fnc_act=np.nan, c_recp_borrow=np.nan, proc_issue_bonds=np.nan,
                                    n_cash_flows_fnc_act=-50., n_incr_cash_cash_equ=30., c_cash_equ_end_period=75.)
        self.assertEqual(free_cash_flow(one_side, self.income).at[1, 'fcfe'], 40.)
        self.assertTrue(pd.isna(free_cash_flow(one_side.assign(c_cash_equ_end_period=78.), self.income).at[1, 'fcfe']))
        both = one_side.assign(stot_cashout_fnc_act=np.nan, c_prepay_amt_borr=np.nan,
                               c_pay_dist_dpcp_int_exp=np.nan, n_cash_flows_fnc_act=np.nan,
                               n_incr_cash_cash_equ=80., c_cash_equ_end_period=125.)
        self.assertTrue(pd.isna(free_cash_flow(both, self.income).at[1, 'fcfe']))
        self.assertTrue(pd.isna(free_cash_flow(self.cash.assign(c_recp_borrow=np.nan), self.income).at[1, 'fcfe']))

    def test_conflicting_latest_disclosure_blocks_the_derived_value(self):
        index = pd.Index([20240930], name='end_date')
        cash = self.cash.set_axis(index).rename(columns={'ann_date': 'f_ann_date'})
        income = self.income.set_axis(index).rename(columns={'ann_date': 'f_ann_date'})
        cols = dict(secid=1, update_flag='1', ts_code='000001.SZ', comp_type='1', report_type='1')
        cash = cash.assign(**cols)
        income = income.assign(**cols)
        amended = pd.concat([income, income.assign(f_ann_date=20241031, fin_exp_int_exp=12.),
                             income.assign(f_ann_date=20241031, fin_exp_int_exp=13.)])
        with (patch.object(fin.CF, 'get', side_effect=lambda day, *_: cash if day == 20240930 else pd.DataFrame()),
              patch.object(fin.IS, 'get', side_effect=lambda day, *_: amended if day == 20240930 else pd.DataFrame()),
              patch.object(fin.FDataAccess, 'supplements', None)):
            self.assertTrue(fin.FinData('fcfe@acc').get_latest(20241029).empty)
            self.assertEqual(fin.FinData('fcfe@acc').get_latest(20241030).at[1], 65.)
            self.assertTrue(pd.isna(fin.FinData('fcfe@acc').get_latest(20241031).at[1]))


class FinancialRatioUnitsTest(unittest.TestCase):
    def test_cne5_warmup_covariance_explicitly_names_factor_rows(self):
        from src.res.factor.risk.cne5 import CALENDAR, TuShareCNE5_Calculator

        model = TuShareCNE5_Calculator()
        factors = ['market', 'size']
        date = model.START_DATE
        with patch.object(CALENDAR, 'trailing', return_value=np.array([date])), \
                patch.object(model, 'get_coef', return_value=pd.DataFrame({'factor_name': factors})):
            covariance = model.calc_common_risk(date)

        self.assertEqual(covariance.columns.tolist(), ['factor_name', *factors])
        self.assertEqual(covariance['factor_name'].tolist(), factors)
        self.assertTrue(covariance[factors].isna().all().all())

    def test_stock_ratios_keep_the_supplier_multiple(self):
        from src.data.loader import DATAVENDOR
        from src.res.factor.calculator import FactorCalculator

        ratios = {'ratio_cash': 'cash_ratio', 'ratio_current': 'current_ratio',
                  'ratio_quick': 'quick_ratio', 'ta_equ': 'assets_to_eqt'}
        for name, field in ratios.items():
            with (self.subTest(name=name),
                  patch.object(DATAVENDOR, 'secid', return_value=pd.Index([0], name='secid')),
                  patch.object(fin.INDI, 'acc_latest', return_value=pd.Series([2.], index=pd.Index([0], name='secid'))) as get):
                result = FactorCalculator.get(name)(20261215)
                self.assertEqual(result.at[0, name], 2.)
                get.assert_called_once_with(field, 20261215)

    def test_cne5_market_leverage_converts_only_the_percentage(self):
        from src.res.factor.risk.cne5 import DATAVENDOR, TuShareCNE5_Calculator

        model = object.__new__(TuShareCNE5_Calculator)
        ids = [1, 2, 3]
        obs = {
            'longdeb_to_debt': [30., np.nan, np.nan],
            'debt_to_eqt': [2., 2., 0.],
            'bps': [6., 6., 6.],
            'debt_to_assets': [66., 66., 0.],
            'assets_to_eqt': [3., 3., 1.],
        }
        with (patch.object(DATAVENDOR.TRADE, 'get_trd', return_value=pd.DataFrame(dict(secid=ids, close=12.))),
              patch.object(fin.INDI, 'acc_latest', side_effect=lambda field, _: pd.Series(obs[field], index=ids)),
              patch.object(model, 'descriptor', side_effect=lambda series, *_: series) as descriptor):
            model.calc_leverage(20261215)
        market = descriptor.call_args_list[0].args[0]
        np.testing.assert_allclose(market, [.3, np.nan, 0.])
