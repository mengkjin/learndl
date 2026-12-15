"""Regressions for cash flow reconciliation and point-in-time selection."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader.free_cash_flow import free_cash_flow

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
