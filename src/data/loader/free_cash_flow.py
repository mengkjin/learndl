"""Cumulative free cash flow from disclosed general-enterprise statements."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ['CASH_FIELDS', 'INCOME_FIELDS', 'INCOME_EVIDENCE', 'FREE_CASH_FLOW_START',
           'free_cash_flow', 'resolve_input_tie']

FREE_CASH_FLOW_START = 20180930
_INFLOW = ('c_recp_cap_contrib', 'c_recp_borrow', 'proc_issue_bonds', 'oth_cash_recp_ral_fnc_act')
_OUTFLOW = ('c_prepay_amt_borr', 'c_pay_dist_dpcp_int_exp', 'oth_cashpay_ral_fnc_act')
CASH_FIELDS = (
    'n_cashflow_act', 'c_pay_acq_const_fiolta', 'stot_cash_in_fnc_act', 'stot_cashout_fnc_act',
    'n_cash_flows_fnc_act', 'n_cashflow_inv_act', 'eff_fx_flu_cash', 'n_incr_cash_cash_equ',
    'c_cash_equ_beg_period', 'c_cash_equ_end_period', *_INFLOW, *_OUTFLOW,
)
INCOME_FIELDS = ('fin_exp_int_exp', 'total_profit', 'income_tax')
INCOME_EVIDENCE = ('revenue', 'fin_exp', 'n_income')


def _zero(value: pd.Series) -> pd.Series:
    return value.abs().le(.011)


def _net_borrowing(cash: pd.DataFrame) -> pd.Series:
    inflow = cash.stot_cash_in_fnc_act
    outflow = cash.stot_cashout_fnc_act
    net = cash.n_cash_flows_fnc_act
    receipts = cash[list(_INFLOW)]
    payments = cash[list(_OUTFLOW)]
    inc_ok = _zero(inflow - receipts.fillna(0).sum(axis=1))
    out_ok = _zero(outflow - payments.fillna(0).sum(axis=1))
    inc_zero = inflow.isna() & receipts.isna().all(axis=1) & _zero(net + outflow)
    out_zero = outflow.isna() & payments.isna().all(axis=1) & _zero(net - inflow)
    detail = pd.concat([receipts, payments], axis=1).fillna(0)
    reconciled = ((inc_ok | inc_zero) & (out_ok | out_zero)
                  & _zero(inflow.fillna(0) - outflow.fillna(0) - net)
                  & detail.ge(0).all(axis=1))
    movement = cash.n_cashflow_act + cash.n_cashflow_inv_act + net + cash.eff_fx_flu_cash.fillna(0)
    balances = cash.c_cash_equ_end_period - cash.c_cash_equ_beg_period
    valid = reconciled & _zero(movement - cash.n_incr_cash_cash_equ) & _zero(balances - cash.n_incr_cash_cash_equ)
    return (detail.c_recp_borrow + detail.proc_issue_bonds - detail.c_prepay_amt_borr).where(valid)


def resolve_input_tie(group: pd.DataFrame, fields: tuple[str, ...]) -> tuple[pd.Series, list[str]]:
    """Reconcile equal-priority versions of one consolidated disclosure."""
    row = group.iloc[0].copy()
    row['_borrowing_blocked'] = group['_borrowing_blocked'].any()
    disputed = [field for field in fields if group[field].nunique(dropna=False) > 1]
    if disputed == ['fin_exp_int_exp']:
        # A sparse duplicate may omit interest. Require agreement on the rest
        # of the income statement evidence, including the tax expense if present.
        interest = group.fin_exp_int_exp.dropna().unique()
        evidence = group[[*INCOME_EVIDENCE, 'total_profit']]
        if (len(interest) == 1 and np.isfinite(interest[0]) and interest[0] >= 0
                and np.isfinite(evidence.to_numpy(dtype=float)).all() and len(evidence.drop_duplicates()) == 1):
            row['fin_exp_int_exp'] = interest[0]
            return row, []
    if fields == CASH_FIELDS and disputed:
        # Blank financing lines are zero only if every version independently
        # reconciles its subtotals, net movement and opening/closing balances.
        optional = (*_INFLOW, *_OUTFLOW, 'stot_cash_in_fnc_act', 'stot_cashout_fnc_act', 'eff_fx_flu_cash')
        if (all(field in optional for field in disputed) and group[disputed].fillna(0).eq(0).all().all()
                and _net_borrowing(group).notna().all()):
            row[disputed] = 0.
            return row, []
        if set(disputed).difference(CASH_FIELDS[:2]):
            row['_borrowing_blocked'] = True
    row[disputed] = np.nan
    return row, disputed


def free_cash_flow(cash: pd.DataFrame, income: pd.DataFrame) -> pd.DataFrame:
    """Compute ACC values from unambiguous consolidated rows for the same disclosure."""
    index = cash.index.union(income.index)
    blocked = cash.get('_borrowing_blocked', pd.Series(False, index=cash.index)).reindex(index, fill_value=False)
    cash = cash.reindex(index=index, columns=['ann_date', *CASH_FIELDS]).astype(float)
    income = income.reindex(index=index, columns=['ann_date', *INCOME_FIELDS]).astype(float)
    base = cash.n_cashflow_act - cash.c_pay_acq_const_fiolta.where(cash.c_pay_acq_const_fiolta.ge(0))
    interest = income.fin_exp_int_exp.where(income.fin_exp_int_exp.ge(0))
    aligned = cash.ann_date.notna() & cash.ann_date.eq(income.ann_date)
    profit = income.total_profit
    expense = income.income_tax
    tax = expense.div(profit.where(profit.gt(0))).where(profit.gt(0) & expense.gt(0), 0.)
    tax = tax.where(profit.notna() & expense.notna() & tax.le(1))
    return pd.DataFrame({
        'fcf': base,
        'fcff': (base - interest * tax).where(aligned),
        'fcfe': (base - interest + _net_borrowing(cash)).where(aligned & ~blocked),
    }, index=index).replace([np.inf, -np.inf], np.nan)
