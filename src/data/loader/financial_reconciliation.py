"""Corroborate disputed indicator fields against visible consolidated filings."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.proj import DB

__all__ = ['statement_for', 'uses_period_end_shares', 'indicator_candidates', 'corroborated_values']

_RATIOS = {
    'bps': ('total_hldr_eqy_exc_min_int', 'total_share', 1),
    'debt_to_assets': ('total_liab', 'total_assets', 100),
    'assets_to_eqt': ('total_assets', 'total_hldr_eqy_inc_min_int', 1),
    'debt_to_eqt': ('total_liab', 'total_hldr_eqy_inc_min_int', 1),
    'longdeb_to_debt': ('total_ncl', 'total_liab', 100),
    'ca_to_assets': ('total_cur_assets', 'total_assets', 100),
    'currentdebt_to_debt': ('total_cur_liab', 'total_liab', 100),
    'current_ratio': ('total_cur_assets', 'total_cur_liab', 1),
}
_CASH_ITEMS = ['money_cap', 'trad_asset', 'notes_receiv', 'accounts_receiv', 'oth_rcv_total']
_DEDUCTIONS = ['intan_assets', 'r_and_d', 'goodwill', 'lt_amor_exp', 'defer_tax_assets']
_PER_SHARE = {
    'revenue_ps': 'revenue',
    'diluted2_eps': 'n_income_attr_p',
    'ocfps': 'n_cashflow_act',
}
_COMPONENTS = {
    'cash_ratio': [*_CASH_ITEMS, 'total_cur_liab'],
    'tangible_asset': ['total_hldr_eqy_exc_min_int', *_DEDUCTIONS],
    'quick_ratio': ['total_cur_assets', 'inventories', 'total_cur_liab'],
    'fcfe': ['free_cashflow', 'c_recp_borrow', 'proc_issue_bonds', 'c_prepay_amt_borr'],
    'eps': ['basic_eps'],
    'gross_margin': ['revenue', 'oper_cost'],
    'profit_dedt': ['n_income_attr_p'],
    'roic': ['income_tax', 'total_profit'],
    **{field: [column] for field, column in _PER_SHARE.items()},
}
_KEYS = ['secid', 'ann_date']


def statement_for(field: str) -> str | None:
    if field in _RATIOS or field in ('cash_ratio', 'quick_ratio', 'tangible_asset'):
        return 'balance'
    if field in ('fcfe', 'ocfps'):
        return 'cashflow'
    if field in ('eps', 'gross_margin', 'profit_dedt', 'roic', 'revenue_ps', 'diluted2_eps'):
        return 'income'
    return None


def uses_period_end_shares(field: str) -> bool:
    """Whether corroboration joins the numerator to period-end shares."""
    return field in _PER_SHARE


def indicator_candidates(rows: pd.DataFrame) -> pd.DataFrame:
    """Normalize legacy numeric IDs and mapped Beijing aliases without ranking tickers."""
    if 'ts_code' not in rows or rows.empty:
        return rows
    codes = rows.ts_code.astype('string')
    numeric = codes.str.fullmatch(r'\d{1,6}', na=False) & pd.to_numeric(codes, errors='coerce').eq(rows.secid)
    if numeric.any():
        codes.loc[numeric] = DB.secid2code(rows.loc[numeric, 'secid'])
    bj = rows.secid.between(920000, 929999) & codes.str.fullmatch(r'\d{6}(?:\.BJ)?', na=False)
    if bj.any():
        # Some partitions retained the symbol, others just the mapped integer.
        mapped = DB.code2secid(codes[bj]).reindex(rows.index)
        codes = codes.mask(bj & rows.secid.eq(mapped), rows.secid.astype(str) + '.BJ')
    return rows.assign(ts_code=codes)


def _reference(rows: pd.DataFrame, field: str) -> pd.Series:
    if field in _PER_SHARE:
        return rows[_PER_SHARE[field]].div(rows.total_share.where(rows.total_share.gt(0)))
    if field in _RATIOS:
        numerator, denominator, scale = _RATIOS[field]
        return rows[numerator].div(rows[denominator].replace(0, np.nan)).mul(scale)
    if field == 'cash_ratio':
        # Match the vendor's reported ratio, prior to the factor's own scaling.
        numerator = rows.money_cap + rows[_CASH_ITEMS[1:]].fillna(0).sum(axis=1)
        return numerator.div(rows.total_cur_liab.replace(0, np.nan))
    if field == 'quick_ratio':
        return (rows.total_cur_assets - rows.inventories.fillna(0)).div(rows.total_cur_liab.replace(0, np.nan))
    if field == 'tangible_asset':
        return rows.total_hldr_eqy_exc_min_int - rows[_DEDUCTIONS].fillna(0).sum(axis=1)
    if field == 'fcfe':
        return (rows.free_cashflow + rows.c_recp_borrow.fillna(0) + rows.proc_issue_bonds.fillna(0)
                - rows.c_prepay_amt_borr.fillna(0))
    if field == 'eps':
        return rows.basic_eps
    if field == 'gross_margin':
        return rows.revenue - rows.oper_cost
    if field == 'profit_dedt':
        return rows.n_income_attr_p
    if field == 'roic':
        # The reported ratio treats negative income tax expense as zero.
        return 1 - rows.income_tax.clip(lower=0).div(rows.total_profit.replace(0, np.nan))
    raise ValueError(field)


def _visible_filings(statement: pd.DataFrame, candidates: pd.DataFrame, date: int, columns: list[str]) -> pd.DataFrame:
    required = [*_KEYS, 'f_ann_date', 'report_type', 'update_flag', *columns]
    if 'proc_issue_bonds' in required and 'proc_issue_bonds' not in statement:
        statement = statement.assign(proc_issue_bonds=np.nan)
    if not set(required).issubset(statement):
        return pd.DataFrame()
    if 'ts_code' in candidates and 'ts_code' in statement:
        required.append('ts_code')
    eligible = statement.secid.isin(candidates.secid)
    if 'end_date' in statement:
        eligible &= pd.to_numeric(statement.end_date, errors='coerce').isin(candidates.end_date)
    filings = statement.loc[eligible, required].reset_index(drop=True)
    for column in ['ann_date', 'f_ann_date', 'report_type', 'update_flag', *columns]:
        filings[column] = pd.to_numeric(filings[column], errors='coerce')
    filings = filings.loc[filings.report_type.eq(1) & filings.f_ann_date.between(filings.ann_date, date)]
    if filings.empty:
        return filings
    filings = indicator_candidates(filings)
    filings = filings.loc[filings.f_ann_date.eq(filings.groupby(_KEYS).f_ann_date.transform('max'))]
    flags = filings.update_flag.fillna(-1)
    return filings.loc[flags.eq(flags.groupby([filings.secid, filings.ann_date]).transform('max'))]


def corroborated_values(
    candidates: pd.DataFrame, field: str, date: int, statement: pd.DataFrame, *,
    balance: pd.DataFrame | None = None,
) -> pd.Series:
    """Return only unique matching candidate values, never synthetic replacements."""
    columns = list(_RATIOS[field][:2]) if field in _RATIOS else _COMPONENTS[field]
    if field == 'profit_dedt' and 'extra_item' not in candidates:
        return pd.Series(dtype=float)
    if 'ts_code' in candidates:
        by_security = candidates.groupby(_KEYS).ts_code
        candidates = candidates.loc[by_security.transform('nunique', dropna=False).eq(1) & candidates.ts_code.notna()]
    filings = _visible_filings(statement, candidates, date, columns)
    if filings.empty:
        return pd.Series(dtype=float)
    if field in _PER_SHARE:
        if balance is None:
            return pd.Series(dtype=float)
        shares = _visible_filings(balance, candidates, date, ['total_share'])
        if shares.empty:
            return pd.Series(dtype=float)
        # A revenue-only restatement can leave the original balance sheet intact.
        # Require the same issuer and original announcement. Never reach past
        # a newer balance sheet, or use this exception for EPS or cash flows.
        join_keys = [*_KEYS, 'f_ann_date']
        if 'ts_code' in filings and 'ts_code' in shares:
            join_keys.append('ts_code')
        shares = shares[join_keys + ['total_share']].drop_duplicates()
        shares = shares.loc[~shares.duplicated(_KEYS, keep=False)]
        if field == 'revenue_ps':
            filings = filings.merge(shares, on=[key for key in join_keys if key != 'f_ann_date'],
                                    suffixes=('', '_balance'), how='inner')
            same = filings.f_ann_date_balance.eq(filings.f_ann_date)
            original = filings.f_ann_date_balance.eq(filings.ann_date)
            filings = filings.loc[same | (original & filings.f_ann_date.gt(filings.ann_date))]
        else:
            filings = filings.merge(shares, on=join_keys, how='inner')
    filings = filings.assign(_reference=_reference(filings, field))
    # Do not filter away a conflicting statement version just because one row matches.
    keys = [*_KEYS, 'ts_code'] if 'ts_code' in filings else _KEYS
    evidence = ['_reference']
    if field == 'fcfe':
        evidence.append('free_cashflow')
    unique = filings[keys + evidence].drop_duplicates()
    unique = unique.loc[~unique.duplicated(subset=_KEYS, keep=False) & np.isfinite(unique._reference)]
    joined = candidates.merge(unique, on=keys, how='inner')
    observed = joined[field]
    expected = joined._reference
    if field == 'profit_dedt':
        observed = observed + joined.extra_item
    if field == 'roic':
        if not {'ebit', 'invest_capital', 'opening_capital'}.issubset(joined):
            return pd.Series(dtype=float)
        average = (joined.invest_capital + joined.opening_capital) / 2
        expected = joined.ebit.mul(expected).div(average.where(average.gt(0))).mul(100)
    # TuShare publishes these indicators to four decimal places.
    reference = expected.to_numpy(dtype=float, na_value=np.nan)
    match = np.isfinite(reference) & np.isclose(observed.to_numpy(dtype=float, na_value=np.nan), reference,
                                                rtol=0, atol=0.00005)
    if field == 'fcfe':
        # Borrowing and repayment lines may be blank. Also verify the candidate's
        # cash flow before financing, so a net debt adjustment alone cannot decide.
        if 'fcff' not in joined:
            return pd.Series(dtype=float)
        match &= np.isclose(joined.fcff.to_numpy(dtype=float, na_value=np.nan), joined.free_cashflow,
                            rtol=0, atol=0.00005)
    if field == 'fcfe' and '_vendor_code' in joined:
        # A vendor may revise both cash-flow metrics on the current Beijing
        # ticker while still returning the former ticker. Exact statement
        # corroboration always wins. Otherwise require both aliases to agree
        # independently with the same reported net borrowing.
        primary = joined.secid.astype(str) + '.BJ'
        codes = joined._vendor_code.astype('string')
        delta = (joined.fcfe - joined.fcff).to_numpy(dtype=float, na_value=np.nan)
        borrowing = (joined._reference - joined.free_cashflow).to_numpy(dtype=float, na_value=np.nan)
        aligned = np.isfinite(delta) & np.isclose(delta, borrowing, atol=.00011, rtol=0)
        evidence_rows = joined.assign(_aligned=aligned, _exact=match)
        groups = evidence_rows.groupby(_KEYS)
        fallback = (joined.secid.between(920000, 929999) & codes.eq(primary)
                    & groups['_vendor_code'].transform('size').eq(2)
                    & groups['_vendor_code'].transform('nunique').eq(2)
                    & groups.fcff.transform('nunique').eq(2)
                    & groups['_aligned'].transform('all') & ~groups['_exact'].transform('any'))
        match |= fallback.to_numpy(dtype=bool, na_value=False)
    matched = joined.loc[pd.Series(match, index=joined.index), [*_KEYS, field]].drop_duplicates()
    return matched.loc[~matched.duplicated(subset=_KEYS, keep=False)].set_index('secid')[field]
