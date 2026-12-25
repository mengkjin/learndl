"""Corroborate disputed indicator fields against visible consolidated filings."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.proj import DB

__all__ = ['statement_for', 'uses_period_end_shares', 'indicator_candidates', 'corroborated_values',
           'corroborate_income', 'calculated_earnings', 'EARNINGS_START', 'EARNINGS_EVIDENCE', 'DEPRECIATION']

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
    if field in _RATIOS or field in ('cash_ratio', 'quick_ratio', 'tangible_asset', 'invest_capital'):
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


def _visible_filings(statement: pd.DataFrame, candidates: pd.DataFrame, date: int, columns: list[str], *,
                     originals: bool = False) -> pd.DataFrame:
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
    kind = (pd.to_numeric(statement.loc[eligible, 'comp_type'], errors='coerce').reset_index(drop=True)
            if originals and 'comp_type' in statement and 'ts_code' in filings else None)
    for column in ['ann_date', 'f_ann_date', 'report_type', 'update_flag', *columns]:
        filings[column] = pd.to_numeric(filings[column], errors='coerce')
    visible = filings.f_ann_date.between(filings.ann_date, date)
    eligible = filings.report_type.eq(1) & visible
    if kind is not None:
        # The pre-adjustment consolidated filing can predate every ordinary
        # statement. It must never compete with a visible ordinary version.
        original = filings.report_type.eq(5) & visible
        invalid = original & (~kind.eq(1) | filings.f_ann_date.ne(filings.ann_date)
                              | ~filings.update_flag.isin([0, 1]))
        eligible |= (original & filings.secid.between(920000, 929999)
                     & ~filings.secid.isin(filings.loc[eligible | invalid, 'secid']))
    filings = filings.loc[eligible]
    if filings.empty:
        return filings
    filings = indicator_candidates(filings)
    filings = filings.loc[filings.f_ann_date.eq(filings.groupby(_KEYS).f_ann_date.transform('max'))]
    flags = filings.update_flag.fillna(-1)
    return filings.loc[flags.eq(flags.groupby([filings.secid, filings.ann_date]).transform('max'))]


def _capital_matches(candidates: pd.DataFrame, date: int, statement: pd.DataFrame) -> pd.Series:
    """Resolve two Beijing vendor amounts at the currently visible balance version."""
    empty = pd.Series(dtype=float)
    if not {'interestdebt', 'ts_code', '_flag'}.issubset(candidates) or 'ts_code' not in statement:
        return empty
    groups = candidates.groupby(_KEYS)
    eligible = (candidates.secid.between(920000, 929999)
                & candidates.ts_code.eq(candidates.secid.astype(str) + '.BJ')
                & groups.ts_code.transform('nunique', dropna=False).eq(1)
                & candidates._flag.lt(99)
                & groups.interestdebt.transform('nunique', dropna=False).eq(1)
                & groups.invest_capital.transform('nunique', dropna=False).eq(2)
                & groups.invest_capital.transform('count').eq(groups.invest_capital.transform('size'))
                & candidates.interestdebt.ge(0))
    candidates = candidates.loc[eligible]
    if candidates.empty:
        return empty
    cols = ['total_assets', 'total_liab', 'total_hldr_eqy_inc_min_int', 'comp_type']
    filings = _visible_filings(statement, candidates, date, cols)
    if filings.empty:
        return empty
    # Do not resurrect a stale balance with another original announcement date.
    filings = filings.loc[filings.f_ann_date.eq(filings.groupby('secid').f_ann_date.transform('max'))]
    unique = filings.drop_duplicates()
    unique = unique.loc[~unique.duplicated('secid', keep=False) & unique.comp_type.eq(1)
                        & unique.update_flag.lt(99) & unique[cols].abs().lt(np.inf).all(axis=1)]
    equity = unique.total_hldr_eqy_inc_min_int
    unique = unique.loc[(unique.total_assets - unique.total_liab - equity).abs().le(.005)]
    joined = candidates.merge(unique, on=[*_KEYS, 'ts_code'])
    delta = joined.invest_capital - (joined.total_hldr_eqy_inc_min_int + joined.interestdebt)
    hits = joined.loc[delta.abs().le(.005), ['secid', 'invest_capital']].drop_duplicates()
    return hits.loc[~hits.duplicated('secid', keep=False)].set_index('secid').invest_capital


def _net_interest_support(joined: pd.DataFrame, date: int, statement: pd.DataFrame) -> pd.Series:
    """Test the indicator's EBIT convention only for a disputed Beijing closing balance."""
    no = pd.Series(False, index=joined.index)
    if 'ts_code' not in joined or 'ts_code' not in statement or joined.empty:
        return no
    groups = joined.groupby(_KEYS)
    disputed = (joined.secid.between(920000, 929999) & joined.ts_code.eq(joined.secid.astype(str) + '.BJ')
                & groups.ebit.transform('size').eq(2) & groups.ebit.transform('nunique').eq(2)
                & groups.invest_capital.transform('nunique').eq(2) & joined.invest_capital.eq(joined._closing)
                & groups.opening_capital.transform('nunique').eq(1) & joined.opening_capital.gt(0))
    rows = joined.loc[disputed]
    if rows.empty:
        return no
    # Unlike the income table, the indicator uses net interest. Do not replace
    # either profit series. Both interest lines must be disclosed independently.
    columns = ['comp_type', 'total_profit', 'income_tax', 'fin_exp_int_exp', 'fin_exp_int_inc']
    visible = _visible_filings(statement, rows, date, columns)
    if visible.empty:
        return no
    visible = visible.loc[visible.f_ann_date.eq(visible.groupby('secid').f_ann_date.transform('max'))]
    one = visible.drop_duplicates()
    one = one.loc[~one.duplicated('secid', keep=False) & one.comp_type.eq(1) & one.update_flag.isin([0, 1])
                  & one[columns].abs().lt(np.inf).all(axis=1)
                  & one.fin_exp_int_exp.ge(0) & one.fin_exp_int_inc.ge(0)]
    expected = one.total_profit + one.fin_exp_int_exp - one.fin_exp_int_inc
    reference = one.assign(_profit=expected).set_index([*_KEYS, 'ts_code'])._profit
    aligned = reference.reindex(pd.MultiIndex.from_frame(rows[[*_KEYS, 'ts_code']]))
    no.loc[disputed] = np.isclose(rows.ebit.to_numpy(dtype=float, na_value=np.nan),
                                 aligned.to_numpy(dtype=float, na_value=np.nan), atol=.005, rtol=0)
    return no


def _cash_components(candidates: pd.DataFrame, date: int, statement: pd.DataFrame) -> pd.Series:
    """Check a missing receivables subtotal against its three disclosed line items."""
    details = ['oth_receiv', 'div_receiv', 'int_receiv']
    columns = [*_COMPONENTS['cash_ratio'], *details, 'comp_type']
    filings = _visible_filings(statement, candidates, date, columns)
    if filings.empty or 'ts_code' not in filings:
        return pd.Series(dtype=float)
    filings = filings.loc[filings.f_ann_date.eq(filings.groupby('secid').f_ann_date.transform('max'))]
    one = filings.drop_duplicates()
    one = one.loc[~one.duplicated('secid', keep=False) & one.comp_type.eq(1) & one.update_flag.isin([0, 1])
                  & one.oth_rcv_total.isna() & one.oth_receiv.gt(0) & one.total_cur_liab.gt(0)
                  & one[details].fillna(0).ge(0).all(axis=1)]
    components = one.assign(oth_rcv_total=one[details].sum(axis=1, min_count=1))
    keys = [*_KEYS, 'ts_code']
    verified = components[keys].assign(_ratio=_reference(components, 'cash_ratio'))
    matches = candidates.merge(verified, on=keys)
    matches = matches.loc[matches.secid.between(920000, 929999)
                          & matches.ts_code.eq(matches.secid.astype(str) + '.BJ')
                          & matches.cash_ratio.sub(matches._ratio).abs().le(.00005)]
    hits = matches[['secid', 'cash_ratio']].drop_duplicates()
    return hits.loc[~hits.duplicated('secid', keep=False)].set_index('secid').cash_ratio


def corroborated_values(
    candidates: pd.DataFrame, field: str, date: int, statement: pd.DataFrame, *,
    balance: pd.DataFrame | None = None, extended: bool = False,
) -> pd.Series:
    """Return only unique matching candidate values, never synthetic replacements."""
    if field == 'invest_capital':
        return _capital_matches(candidates, date, statement)
    columns = list(_RATIOS[field][:2]) if field in _RATIOS else _COMPONENTS[field]
    if field == 'profit_dedt' and 'extra_item' not in candidates:
        return pd.Series(dtype=float)
    if 'ts_code' in candidates:
        by_security = candidates.groupby(_KEYS).ts_code
        candidates = candidates.loc[by_security.transform('nunique', dropna=False).eq(1) & candidates.ts_code.notna()]
    original = extended and (field == 'revenue_ps' or (field == 'roic' and '_closing' in candidates))
    filings = _visible_filings(statement, candidates, date, columns, originals=original)
    if filings.empty:
        return pd.Series(dtype=float)
    if field == 'roic' and '_closing' in candidates:
        bj = filings.secid.between(920000, 929999)
        latest = filings.f_ann_date.eq(filings.groupby('secid').f_ann_date.transform('max'))
        current = filings.loc[bj & latest].drop_duplicates()
        current = current.loc[~current.duplicated('secid', keep=False) & current.update_flag.lt(99)]
        filings = pd.concat([filings.loc[~bj], current], ignore_index=True)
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
        if '_closing' in joined:
            bj = joined.secid.between(920000, 929999)
            same_ebit = joined.groupby(_KEYS).ebit.transform('nunique', dropna=False).eq(1)
            supported = same_ebit | joined._verified_ratio
            if extended:
                supported |= _net_interest_support(joined, date, statement)
            expected = expected.where(~bj | (supported & joined.invest_capital.eq(joined._closing)))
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
    result = matched.loc[~matched.duplicated(subset=_KEYS, keep=False)].set_index('secid')[field]
    if field == 'cash_ratio' and extended:
        unresolved = candidates.loc[~candidates.secid.isin(matched.secid)]
        if not unresolved.empty:
            components = _cash_components(unresolved, date, statement)
            if not components.empty:
                result = pd.concat([result, components])
    return result


# The separate interest-expense line becomes broadly available from 2018Q3.
EARNINGS_START = 20180930
DEPRECIATION = ('depr_fa_coga_dpba', 'amort_intang_assets', 'lt_amort_deferred_exp')
EARNINGS_EVIDENCE = ('report_type', 'total_revenue', 'operate_profit', 'total_profit', 'n_income')


def calculated_earnings(income: pd.DataFrame, cash: pd.DataFrame | None = None) -> pd.DataFrame:
    """Project-defined YTD profits. Inputs are already selected, consolidated general-company filings."""
    interest = income.fin_exp_int_exp.where(income.fin_exp_int_exp.ge(0))
    ebit = income.total_profit + interest
    result = ebit.where(np.isfinite(ebit)).to_frame('computed_ebit')
    if cash is not None:
        cash = cash.reindex(income.index)
        same = income.ann_date.eq(cash.ann_date) & income.ts_code.notna() & income.ts_code.eq(cash.ts_code)
        amounts = cash[list(DEPRECIATION)]
        # This separate research definition always includes disclosed lease depreciation.
        lease = cash.use_right_asset_dep.fillna(0)
        complete = amounts.ge(0).all(axis=1) & lease.ge(0)
        total = ebit + amounts.sum(axis=1, min_count=len(DEPRECIATION)) + lease
        result['computed_ebitda'] = total.where(same & complete & np.isfinite(total))
    return result


def _same_disclosure(raw: pd.DataFrame, group: pd.DataFrame, fields: tuple[str, ...], *,
                     indicator: bool = False, optional: tuple[str, ...] = (),
                     vendor_only: bool = False, same_dates: bool = False) -> pd.Series | None:
    day = 'ann_date' if indicator else 'f_ann_date'
    required = {'secid', 'ts_code', day, 'update_flag', *fields}
    if not indicator:
        required.update(('report_type', 'comp_type'))
    if not required.issubset(raw):
        return None
    first = group.iloc[0]
    rows = raw.loc[raw.secid.eq(first.secid) & raw[day].astype(str).eq(str(int(first.ann_date)))]
    if not indicator:
        rows = rows.loc[rows.report_type.astype(str).eq('1')]
    if 'end_date' in rows:
        rows = rows.loc[rows.end_date.astype(str).eq(str(int(first.end_date)))]
    flags = pd.to_numeric(rows.update_flag, errors='coerce').fillna(-1)
    if vendor_only and not flags.isin([0, 1]).all():
        return None
    rows = rows.loc[flags.eq(flags.max())]
    if same_dates and ('ann_date' not in rows
                       or set(rows.ann_date.astype(str)) != set(group.vendor_ann_date.astype(str))):
        return None
    if (rows.empty or rows.ts_code.isna().any() or not rows.ts_code.eq(first.ts_code).all()
            or (not indicator and not rows.comp_type.astype(str).eq(str(first.comp_type)).all())):
        return None
    # A missing optional line may be absent throughout, never inconsistent across top rows.
    columns = [*fields, *(name for name in optional if name in rows and rows[name].notna().any())]
    values = rows[columns].apply(pd.to_numeric, errors='coerce').drop_duplicates()
    if len(values) != 1 or not np.isfinite(values.to_numpy(dtype=float)).all():
        return None
    return values.iloc[0]


def _profit_evidence(row: pd.Series, income: pd.DataFrame | None, cash: pd.DataFrame,
                     group: pd.DataFrame) -> bool:
    """Verify the monetary levels independently of the cost sign or the spread."""
    columns = ['total_revenue', 'operate_profit', 'total_profit', 'n_income', 'n_income_attr_p', 'total_cogs',
               'assets_impair_loss', 'ebit', 'ebitda']
    if (income is None or not {'secid', 'ts_code', 'ann_date', 'f_ann_date', 'report_type', 'comp_type',
                               'update_flag', *columns}.issubset(income)):
        return False
    copies = income.loc[income.secid.eq(row.secid) & income.ts_code.eq(row.ts_code)
                        & income.f_ann_date.astype(str).eq(str(int(row.ann_date)))
                        & income.ann_date.astype(str).eq(str(int(row.vendor_ann_date)))
                        & income.report_type.astype(str).eq('1') & income.comp_type.astype(str).eq('1')]
    if 'end_date' in copies:
        copies = copies.loc[copies.end_date.astype(str).eq(str(int(row.end_date)))]
    flags = pd.to_numeric(copies.update_flag, errors='coerce')
    if copies.empty or not flags.isin([0, 1]).all() or flags.max() != row['_flag']:
        return False
    # A contradictory unpreferred copy vetoes this route even when the
    # expense subtotal and the depreciation of both pairs agree.
    if not np.allclose(copies[columns].to_numpy(dtype=float, na_value=np.nan),
                       row[columns].to_numpy(dtype=float, na_value=np.nan), atol=.005, rtol=0):
        return False
    if flags.lt(row['_flag']).any():
        return True
    # Without a second copy require an exact, unique profit-level identity.
    # Historical vendor series can present net interest in either layout.
    items = ['invest_income', 'fv_value_chg_gain', 'forex_gain']
    interest = ['fin_exp_int_exp', 'fin_exp_int_inc']
    if not {*items, *interest}.issubset(group) or len(group[items + interest].drop_duplicates()) != 1:
        return False
    disposal = _same_disclosure(cash, group, ('loss_disp_fiolta',), vendor_only=True)
    if disposal is None:
        return False
    base = row.operate_profit + row.fin_exp - row[items].sum() + disposal.loss_disp_fiolta
    match = group.ebit.sub(base).abs().le(.005)
    if row[interest].notna().all() and row[interest].ge(0).all():
        net = base - row.fin_exp_int_exp + row.fin_exp_int_inc
        match |= group.ebit.sub(net).abs().le(.005)
    return bool(match.sum() == 1 and group.loc[match, 'ebit'].iloc[0] == row.ebit)


def _historical_cost_row(group: pd.DataFrame, cash: pd.DataFrame, indicator: pd.DataFrame | None,
                         income: pd.DataFrame | None) -> pd.DataFrame:
    """Resolve opposite signs for impairment inside the pre-2019 consolidated cost subtotal."""
    costs = ['oper_cost', 'biz_tax_surchg', 'admin_exp', 'fin_exp', 'sell_exp', 'rd_exp']
    common = ['total_cogs', 'n_income_attr_p', 'revenue', *costs]
    required = ['total_cogs', 'n_income_attr_p', 'revenue', *costs[:4], 'assets_impair_loss']
    if (not {*common, *required}.issubset(group) or len(group[common].drop_duplicates()) != 1
            or not np.isfinite(group[required].to_numpy(dtype=float, na_value=np.nan)).all()):
        return group
    first = group.iloc[0]
    loss = group.assets_impair_loss
    if (first.total_revenue != first.revenue or first.total_cogs <= 0
            or abs(loss.sum()) > .005 or loss.abs().min() <= .005):
        return group
    # An entirely unreported selling or R&D line cannot explain a residual.
    # The disclosed lines, including the sign of impairment, must tie to the cent.
    residual = first.total_cogs - first[costs].sum()
    hit = group.loc[loss.sub(residual).abs().le(.005)]
    if len(hit) != 1 or not _profit_evidence(hit.iloc[0], income, cash, group):
        return group
    details = _same_disclosure(cash, group, (DEPRECIATION[0],), vendor_only=True,
                               optional=(*DEPRECIATION[1:], 'use_right_asset_dep', 'prov_depr_assets'))
    if details is None or details.get('prov_depr_assets', 0.) * residual < 0:
        return group
    dep = details.drop(labels=['prov_depr_assets', 'use_right_asset_dep'], errors='ignore')
    if len(dep) < 2 or dep.lt(0).any() or dep.sum() <= 0 or details.get('use_right_asset_dep', 0.) != 0:
        return group
    if len(dep) < 3:
        # With one omitted line we need an independent same-day aggregate.
        # Only the spread corroborates D&A. Indicator profit levels differ.
        if indicator is None:
            return group
        other = _same_disclosure(indicator, group, ('ebit', 'ebitda'), indicator=True, vendor_only=True)
        if other is None or abs(other.ebitda - other.ebit - dep.sum()) > .005:
            return group
    return hit if (group.ebitda - group.ebit).sub(dep.sum()).abs().le(.005).all() else group


def _historical_bank_row(group: pd.DataFrame, cash: pd.DataFrame) -> pd.DataFrame:
    """Require a reviewed bank batch, both cash-flow spreads and the independent provision."""
    first = group.iloc[0]
    key = int(first.secid), int(first.end_date), int(first.ann_date)
    if key not in {
        (1227, 20161231, 20190328), (1227, 20170630, 20171113), (1227, 20181231, 20211207),
        (2966, 20171231, 20190617), (600908, 20171231, 20180330), (600908, 20181231, 20190330),
    }:
        return group
    fields = ['other_bus_cost', 'assets_impair_loss']
    if (not set(fields).issubset(group) or len(group[fields].drop_duplicates()) != 1
            or not np.isfinite(group[fields].to_numpy(dtype=float, na_value=np.nan)).all()
            or first.other_bus_cost < 0 or first.assets_impair_loss <= 0):
        return group
    # Lanzhou's combined amortization is carried on one line in these IPO
    # statements. A third nonzero component would invalidate this convention.
    amounts = _same_disclosure(cash, group, ('prov_depr_assets', *DEPRECIATION[:2]),
                               optional=(DEPRECIATION[2], 'use_right_asset_dep'), vendor_only=True)
    if (amounts is None or amounts.lt(0).any() or amounts.get('use_right_asset_dep', 0.) != 0
            or abs(amounts.prov_depr_assets - first.assets_impair_loss) > .005):
        return group
    if int(first.secid) == 1227:
        if amounts.get(DEPRECIATION[2], 0.) != 0:
            return group
    elif DEPRECIATION[2] not in amounts:
        return group
    spread = amounts.drop(labels=['prov_depr_assets']).sum()
    if spread <= 0 or not (group.ebitda - group.ebit).sub(spread).abs().le(.005).all():
        return group
    profit = first.operate_profit + first.other_bus_cost + first.assets_impair_loss
    hit = group.loc[group.ebit.sub(profit).abs().le(.005)]
    return hit if len(hit) == 1 else group


def _qilu_first_quarter(group: pd.DataFrame, cash: pd.DataFrame) -> pd.DataFrame:
    """The three reviewed Q1 comparisons have one reproducible EBIT and no EBITDA."""
    first = group.iloc[0]
    fields = ['invest_income', 'fv_value_chg_gain', 'forex_gain', 'n_income_attr_p']
    if ((int(first.end_date), int(first.ann_date)) not in {
            (20160331, 20170428), (20170331, 20170428), (20180331, 20180428)}
            or first.ts_code != '601665.SH' or not set(fields).issubset(group)
            or len(group[fields].drop_duplicates()) != 1 or group.ebitda.notna().any()
            or group.ebit.notna().sum() != 1
            or not np.isfinite(group[fields].to_numpy(dtype=float, na_value=np.nan)).all()):
        return group
    # Both raw copies must carry the same three cash-flow totals as well.
    flow = _same_disclosure(cash, group, ('n_cashflow_act', 'n_cashflow_inv_act', 'n_cash_flows_fnc_act'),
                            vendor_only=True, same_dates=True)
    if flow is None:
        return group
    reference = first.operate_profit - first.invest_income - first.fv_value_chg_gain - first.forex_gain
    matched = group.loc[group.ebit.sub(reference).abs().le(.005)]
    return matched if len(matched) == 1 else group


def _historical_rows(group: pd.DataFrame, cash: pd.DataFrame, indicator: pd.DataFrame | None,
                     income: pd.DataFrame | None) -> pd.DataFrame:
    """Inspect only intact, same-priority pairs on one actual disclosure day."""
    first = group.iloc[0]
    if (len(group) != 2 or 'vendor_ann_date' not in group or not 20160331 <= int(first.end_date) <= 20181231
            or len(group[['secid', 'end_date', 'ann_date', '_flag']].drop_duplicates()) != 1
            or not group._flag.isin([0, 1]).all()):
        return group
    days = pd.to_numeric(group.vendor_ann_date, errors='coerce')
    if days.nunique() != 2 or not days.between(int(first.end_date), int(first.ann_date)).all():
        return group
    if int(first.secid) == 601665 and str(first.comp_type) == '2' and int(first.end_date) % 10000 == 331:
        return _qilu_first_quarter(group, cash)
    if not np.isfinite(group[['ebit', 'ebitda']].to_numpy(dtype=float, na_value=np.nan)).all():
        return group
    if str(first.comp_type) == '1':
        return _historical_cost_row(group, cash, indicator, income)
    return _historical_bank_row(group, cash)


def _complementary_profit_row(group: pd.DataFrame, cash: pd.DataFrame,
                              indicator: pd.DataFrame | None) -> pd.DataFrame:
    """Distinguish an omitted profit pair on a second symbol or a specialist template."""
    common = ['secid', 'ann_date', 'end_date', '_flag', 'n_income_attr_p', *EARNINGS_EVIDENCE]
    if (len(group) != 2 or not {*common, 'vendor_ann_date', 'ebit', 'ebitda', 'ts_code', 'comp_type'}.issubset(group)
            or group[common].isna().any().any() or len(group[common].drop_duplicates()) != 1
            or not group._flag.isin([0, 1]).all() or not group.report_type.astype(str).eq('1').all()
            or not pd.to_numeric(group.vendor_ann_date, errors='coerce').eq(group.ann_date).all()):
        return group
    values = group[['ebit', 'ebitda']]
    filled = group.loc[values.notna().all(axis=1)]
    if (len(filled) != 1 or not values.isna().all(axis=1).any()
            or not np.isfinite(filled[['ebit', 'ebitda']].to_numpy(dtype=float)).all()):
        return group
    row = filled.iloc[0]
    kinds = set(group.comp_type.astype(str))
    if (str(row.comp_type) != '1' or group.ts_code.isna().any()
            or not {'secid', 'ts_code', 'report_type', 'comp_type', 'ann_date', 'f_ann_date', 'update_flag'}.issubset(cash)):
        return group
    date = str(int(row.ann_date))
    same = cash.loc[cash.secid.eq(row.secid) & cash.f_ann_date.astype(str).eq(date)
                    & cash.report_type.astype(str).eq('1')]
    if 'end_date' in same:
        same = same.loc[same.end_date.astype(str).eq(str(int(row.end_date)))]
    flags = pd.to_numeric(same.update_flag, errors='coerce')
    if not flags.isin([0, 1]).all():
        return group
    same = same.loc[flags.eq(flags.max())]
    if same.empty or not same.ann_date.astype(str).eq(date).all() or not same.comp_type.astype(str).isin(kinds).all():
        return group
    if kinds == {'1'}:
        # Both symbols must map to the same issuer on both statements.
        if (not 920000 <= int(row.secid) < 930000 or group.ts_code.nunique() != 2
                or set(same.ts_code) != set(group.ts_code) or indicator is None
                or not {'secid', 'ts_code'}.issubset(indicator)):
            return group
        current = indicator_candidates(group.reset_index(drop=True))
        if not current.ts_code.eq(f'{int(row.secid)}.BJ').all():
            return group
        same = indicator_candidates(same.reset_index(drop=True))
        ratios = indicator_candidates(indicator.loc[indicator.secid.eq(row.secid)].reset_index(drop=True))
        other = _same_disclosure(ratios, current, ('ebit', 'ebitda'), indicator=True, vendor_only=True)
        if other is None or abs(other.ebitda - other.ebit - (row.ebitda - row.ebit)) > .005:
            return group
        fields = _same_disclosure(same, current, DEPRECIATION[:2],
                                  optional=(DEPRECIATION[2], 'use_right_asset_dep'), vendor_only=True)
    elif kinds in ({'1', '4'}, {'1', '7'}) and group.ts_code.nunique() == 1:
        # Require the full expense breakdown, including the leased-asset line,
        # on the template containing the vendor pair. Reject disagreeing copies.
        components = (*DEPRECIATION, 'use_right_asset_dep')
        if (not set(components).issubset(same) or len(same[list(components)].drop_duplicates()) != 1
                or not same.ts_code.eq(row.ts_code).all()):
            return group
        general = same.loc[same.comp_type.astype(str).eq('1')]
        fields = _same_disclosure(general, filled, components, vendor_only=True)
    else:
        return group
    if fields is None or fields.lt(0).any() or fields.sum() <= 0:
        return group
    return filled if abs(row.ebitda - row.ebit - fields.sum()) <= .005 else group


def corroborate_income(group: pd.DataFrame, field: str, evidence: pd.DataFrame, *,
                       frozen: bool = False, prior: bool = False,
                       indicator: pd.DataFrame | None = None, income: pd.DataFrame | None = None) -> pd.DataFrame:
    """Narrow tied vendor rows only with a unique match from the very same disclosure."""
    keys = ['ts_code', 'comp_type', *EARNINGS_EVIDENCE]
    if (not set(keys).issubset(group) or group[keys].isna().any().any()
            or len(group[keys].drop_duplicates()) != 1 or group['_flag'].ge(99).any()):
        if not frozen and not prior and field in ('ebit', 'ebitda'):
            return _complementary_profit_row(group, evidence, indicator)
        return group
    first = group.iloc[0]
    kind = str(first.comp_type)
    if str(first.report_type) != '1' or kind not in ('1', '2'):
        return group
    # Interest-expense coverage limits independent calculation, not verification
    # of the spread between two observed profits in one consolidated filing.
    if int(first.end_date) < EARNINGS_START and (frozen or field not in ('ebit', 'ebitda')):
        return group
    if field in ('rd_exp', 'core_rd_exp'):
        costs = ['admin_exp', 'sell_exp', 'fin_exp']
        if (kind != '1' or not set(costs).issubset(group) or first.total_revenue <= 0
                or group[costs].isna().any().any() or len(group[costs].drop_duplicates()) != 1):
            return group
        ratios = _same_disclosure(evidence, group, ('adminexp_of_gr', 'expense_of_sales'), indicator=True)
        if ratios is None:
            return group
        admin = first.admin_exp + group[field]
        expenses = admin + first.sell_exp + first.fin_exp
        matches = group.loc[group[field].ge(0)
                            & (admin * 100 / first.total_revenue - ratios.adminexp_of_gr).abs().le(.00005)
                            & (expenses * 100 / first.total_revenue - ratios.expense_of_sales).abs().le(.00005)]
        return matches if matches[field].nunique() == 1 else group

    if not {'ebit', 'ebitda'}.issubset(group):
        return group
    # Compare actual row pairs, never a Cartesian product of the two fields.
    amounts = _same_disclosure(evidence, group, DEPRECIATION, optional=('use_right_asset_dep',))
    pairs = group.iloc[:0]
    if amounts is not None and amounts.ge(0).all():
        base_da = amounts[list(DEPRECIATION)].sum()
        spread = group.ebitda - group.ebit
        three = spread.sub(base_da).abs().le(.005) & (base_da > 0)
        four = spread.sub(amounts.sum()).abs().le(.005) & (amounts.get('use_right_asset_dep', 0) > 0)
        if three.any() and four.any() and not three.equals(four):
            return group
        pairs = group.loc[three | four]
    # These IPO batches contain two distinct vendor conventions. A partial
    # cash-flow statement must not settle EBIT separately from EBITDA.
    if kind == '2' and (int(first.secid), int(first.end_date), int(first.ann_date)) in {
        (1227, 20191231, 20211207), (1227, 20201231, 20211207), (1227, 20210630, 20211207),
        (601187, 20191231, 20200908), (601187, 20200630, 20200908),
        (601528, 20191231, 20210512), (601665, 20210331, 20210507),
    }:
        return pairs if len(pairs[['ebit', 'ebitda']].drop_duplicates()) == 1 else group
    # A common historical bank reporting convention. Use only to discriminate
    # between existing numeric candidates, never to impute a missing profit.
    bank = ['other_bus_cost', 'assets_impair_loss']
    # comp_type=2 also contains futures firms. Restrict the historical
    # convention to reviewed bank filings, including the original IPO codes.
    historical = (kind == '2' and not frozen and not prior and 20151231 <= int(first.end_date) < 20191231
                  and 'assets_impair_loss' in group and group.assets_impair_loss.notna().all()
                  and group.assets_impair_loss.nunique() == 1 and first.assets_impair_loss >= 0
                  and group[['ebit', 'ebitda']].notna().all().all()
                  and len(pairs[['ebit', 'ebitda']].drop_duplicates()) == 2
                  and len(group[['ebit', 'ebitda']].drop_duplicates()) == 2)
    if (kind == '2' and int(first.secid) in {1227, 601187, 601528, 601665, 601825, 601963}
            and (historical or 20191231 <= int(first.end_date) <= 20211231)
            and set(bank).issubset(group) and group.ebit.nunique() > 1
            and group.other_bus_cost.nunique(dropna=False) == 1 and pd.notna(first.other_bus_cost)):
        base = first.operate_profit + first.other_bus_cost
        if group.assets_impair_loss.nunique(dropna=False) > 1:
            # Previously only the spread could settle a mixed-loss group.
            # Preserve that decision, including a uniquely verified reversal.
            distinct = len(pairs[['ebit', 'ebitda']].drop_duplicates())
            if distinct == 1:
                return pairs
            if frozen or distinct == 0:
                return group
            # A blank and one explicit loss may describe the same provision.
            # The independent cash-flow amount must agree with the unique
            # disclosed loss. It can support the profit pair on either row.
            losses = group.assets_impair_loss.dropna().unique()
            if len(losses) != 1 or not np.isfinite(losses[0]) or losses[0] <= 0:
                return group
            provision = _same_disclosure(evidence, group, ('prov_depr_assets',))
            if (provision is None or abs(provision.prov_depr_assets - losses[0]) > .005
                    or group.ebit.sub(base).abs().le(.005).any()):
                return group
            match = group.ebit.sub(base + provision.prov_depr_assets).abs().le(.005)
            if not match.any():
                return group
        elif pd.notna(first.assets_impair_loss):
            match = group.ebit.sub(base + first.assets_impair_loss).abs().le(.005)
        else:
            match = group.ebit.sub(base).abs().le(.005)
            # A separate asset impairment can appear only in the cash-flow
            # reconciliation. Never add it twice or assume it is credit loss.
            provision = _same_disclosure(evidence, group, ('prov_depr_assets',))
            if provision is not None:
                match |= group.ebit.sub(base + provision.prov_depr_assets).abs().le(.005)
        matches = group.loc[match]
        if matches.ebit.nunique() == 1:
            if amounts is not None:
                pairs = pairs.loc[pairs.ebit.eq(matches.ebit.iloc[0])]
    if len(pairs[['ebit', 'ebitda']].drop_duplicates()) == 1:
        return pairs
    if not frozen and not prior and field in ('ebit', 'ebitda'):
        return _historical_rows(group, evidence, indicator, income)
    return group
