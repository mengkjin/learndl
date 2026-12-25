"""Verify complementary rows of one consolidated filing before choosing a vendor value."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .financial_reconciliation import EARNINGS_START, corroborate_income
from .financial_supplements import FinancialSupplements

__all__ = ['corroborate_statement', 'STATEMENT_CHECKS']

_BALANCE = ('inventories', 'money_cap', 'fix_assets')
_R_AND_D = ('rd_exp', 'core_rd_exp')
STATEMENT_CHECKS = frozenset([
    *(('balance', field) for field in _BALANCE),
    *(('income', field) for field in (*_R_AND_D, 'total_revenue')),
])


def _agreed(rows: pd.DataFrame, columns: list[str]) -> bool:
    if not set(columns).issubset(rows):
        return False
    values = rows[columns].apply(pd.to_numeric, errors='coerce')
    return bool(len(values.drop_duplicates()) == 1 and np.isfinite(values.to_numpy(dtype=float)).all())


def _balance_pair(rows: pd.DataFrame, field: str) -> bool:
    # Require the same balanced consolidated totals, not just matching symbols.
    totals = ['total_assets', 'total_liab', 'total_hldr_eqy_inc_min_int',
              'total_hldr_eqy_exc_min_int', 'total_liab_hldr_eqy']
    if not _agreed(rows, totals) or rows.ts_code.nunique() != 1 or rows.ann_date.nunique() != 1:
        return False
    full = rows.loc[rows[field].notna()].iloc[0]
    blank = rows.loc[rows[field].isna()].iloc[0]
    if (full.total_assets <= 0 or full[field] > full.total_assets or full.total_assets != full.total_liab_hldr_eqy
            or abs(full.total_assets - full.total_liab - full.total_hldr_eqy_inc_min_int) > .005):
        return False
    kinds = str(full.comp_type), str(blank.comp_type)
    if field == 'money_cap':
        # The futures template carries the identical balance on the bank cash line.
        cash = blank.get('cash_reser_cb')
        return kinds == ('1', '7') and pd.notna(cash) and cash == full.money_cap
    if field == 'fix_assets':
        return (kinds == ('4', '1') and _agreed(rows, ['fix_assets_total'])
                and full.fix_assets_total == full.fix_assets)
    # The banking template does not represent the commodity inventory line.
    # Require the matching futures layout, including its separately itemized
    # receivables and payables, and the identical cash balance on both rows.
    details = ['oth_receiv', 'oth_payable']
    return bool(kinds == ('7', '2') and _agreed(rows, ['cash_reser_cb']) and full.cash_reser_cb > 0
                and set(details).issubset(rows) and blank[details].isna().all()
                and full[details].notna().all() and full[details].between(0, full.total_assets, inclusive='right').all()
                and full.inventories + full.cash_reser_cb <= full.total_assets)


def _income_pair(rows: pd.DataFrame, field: str, indicators: pd.DataFrame) -> bool:
    if (not rows.comp_type.astype(str).eq('1').all()
            or not _agreed(rows, ['total_cogs', 'operate_profit', 'total_profit', 'n_income'])):
        return False
    full = rows.loc[rows[field].notna()].iloc[0]
    day = int(full.f_ann_date)
    if field in _R_AND_D:
        if int(full.end_date) < EARNINGS_START or rows.ann_date.nunique() != 1:
            return False
        # A dated issuer transition was checked before merging these tickers.
        # Reuse both published expense ratios, using the ticker carrying R&D.
        if not {'secid', 'ann_date'}.issubset(indicators):
            return False
        other = indicators.secid.isin(rows.secid) & indicators.secid.ne(full.secid)
        if (other & indicators.ann_date.astype(str).eq(str(day))).any():
            return False
        pair = rows.assign(ann_date=day, secid=full.secid, ts_code=full.ts_code,
                           _flag=pd.to_numeric(rows.update_flag))
        verified = corroborate_income(pair, field, indicators)
        return len(verified) == 1 and verified[field].iloc[0] == full[field]
    # Pre-revenue filings can encode no sales as zero or a blank. Require the
    # same-day indicator to reconcile revenue less cost to exactly minus cost.
    if (full.total_revenue != 0 or rows.ts_code.nunique() != 1 or full.total_cogs <= 0
            or 'revenue' not in rows or not rows.revenue.isna().all()
            or not {'secid', 'ts_code', 'ann_date', 'update_flag', 'op_income'}.issubset(indicators)):
        return False
    same = indicators.loc[indicators.secid.eq(full.secid) & indicators.ann_date.astype(str).eq(str(day))]
    if 'end_date' in same:
        same = same.loc[same.end_date.astype(str).eq(str(int(full.end_date)))]
    flags = pd.to_numeric(same.update_flag, errors='coerce')
    top = same.loc[flags.eq(flags.max())]
    return bool(flags.max() in (0, 1) and top.ts_code.eq(full.ts_code).all() and _agreed(top, ['op_income'])
                and abs(top.op_income.iloc[0] + full.total_cogs) <= .005)


def corroborate_statement(
    group: pd.DataFrame, field: str, raw: pd.DataFrame, indicators: pd.DataFrame | None = None,
    supplements: FinancialSupplements | None = None,
) -> pd.DataFrame:
    """Keep a single supplier row only when its blank peer is independently explained."""
    source = 'rd_exp' if field == 'core_rd_exp' else field
    keys = ['secid', 'ts_code', 'ann_date', 'comp_type']
    if (len(group) != 2 or not {*keys, '_flag', field, 'end_date'}.issubset(group)
            or group[field].count() != 1 or group[keys].isna().any().any()
            or group[['secid', 'ann_date', 'end_date']].drop_duplicates().shape[0] != 1
            or not group._flag.isin([0, 1]).all() or group._flag.nunique() != 1
            or not {*keys, 'update_flag', 'report_type', 'f_ann_date', source}.issubset(raw)):
        return group
    match = group.loc[group[field].notna()]
    candidate = match.iloc[0]
    if not np.isfinite(candidate[field]) or candidate[field] < 0:
        return group
    secid, period, day = int(candidate.secid), int(candidate.end_date), int(candidate.ann_date)
    ids = (secid,)
    if group.ts_code.nunique() > 1:
        alias = supplements.issuer_transition(secid, period) if supplements else None
        if field not in _R_AND_D or not alias or set(group.ts_code) != {f'{i}.BJ' for i in alias[:2]}:
            return group
        ids = alias[:2]
    rows = raw.loc[raw.secid.isin(ids) & raw.f_ann_date.astype(str).eq(str(day))]
    if 'end_date' not in rows:
        rows = rows.assign(end_date=period)
    rows = rows.loc[rows.end_date.astype(str).eq(str(period))]
    rows = rows.loc[pd.to_numeric(rows.update_flag, errors='coerce').eq(candidate['_flag'])]
    if (len(rows) != 2 or rows[source].count() != 1 or not rows.report_type.astype(str).eq('1').all()
            or not pd.to_numeric(rows.ann_date, errors='coerce').between(period, day).all()
            or set(rows.ts_code) != set(group.ts_code) or set(rows.comp_type) != set(group.comp_type)):
        return group
    full = rows.loc[rows[source].notna()].iloc[0]
    if (full[source], full.ts_code, full.comp_type) != (candidate[field], candidate.ts_code, candidate.comp_type):
        return group
    if field in _BALANCE:
        return match if _balance_pair(rows, field) else group
    if field == 'core_rd_exp':
        rows = rows.assign(core_rd_exp=rows.rd_exp)
    return match if indicators is not None and _income_pair(rows, field, indicators) else group
