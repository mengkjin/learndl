"""Replay a logged disclosure at its PIT boundaries without modifying source partitions."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from typing import TypedDict

import numpy as np
import pandas as pd

from . import financial_data as fin
from .financial_earnings import earnings_review
from .financial_reconciliation import DEPRECIATION, EARNINGS_EVIDENCE, statement_for, _same_disclosure
from .free_cash_flow import CASH_FIELDS, INCOME_FIELDS, free_cash_flow

__all__ = ['review_disclosure', 'shadow_earnings_pair']


class _Snapshot(TypedDict):
    secid: int
    values: dict[str, float | None]
    blocked: bool


def _previous(day: int) -> int:
    return int((datetime.strptime(str(day), '%Y%m%d') - timedelta(days=1)).strftime('%Y%m%d'))


def _snapshot(frame: pd.DataFrame, key: tuple[int, int]) -> _Snapshot:
    values: dict[str, float | None] = {}
    if key in frame.index:
        for name in frame.columns:
            value = frame.at[key, name]
            values[str(name)] = (float(value) if isinstance(value, (float, int, np.floating, np.integer))
                                 and np.isfinite(value) else None)
    return {'secid': key[0], 'values': values, 'blocked': key in frame.attrs.get(fin._PIT_BLOCKED, ())}


def _source_rows(raw: pd.DataFrame, ids: tuple[int, ...], day_col: str, day: int,
                 fields: tuple[str, ...]) -> list[dict[str, object]]:
    if raw.empty or not {'secid', day_col, 'update_flag'}.issubset(raw):
        return []
    same = raw.loc[raw.secid.isin(ids) & pd.to_numeric(raw[day_col], errors='coerce').eq(day)
                   & ~pd.to_numeric(raw.update_flag, errors='coerce').eq(99)]
    columns = ['secid', 'ts_code', 'ann_date', 'f_ann_date', 'report_type', 'comp_type', 'update_flag', *fields]
    # Preserve every original pair, including its nulls and lower priority rows.
    kept = [c for c in dict.fromkeys(columns) if c in same]
    return json.loads(same[kept].to_json(orient='records', double_precision=15))


def shadow_earnings_pair(previous: pd.DataFrame, current: pd.DataFrame, cash: pd.DataFrame,
                         secid: int, period: int, day: int) -> tuple[float, float] | None:
    """Diagnostic only. Require the entire archived pair and same-version depreciation."""
    amounts = ['ebit', 'ebitda']
    identity = ['ts_code', 'comp_type', *EARNINGS_EVIDENCE]
    columns = [*identity, 'ann_date', *amounts]

    def top(raw: pd.DataFrame) -> pd.DataFrame:
        if not {'secid', 'f_ann_date', 'update_flag', *columns}.issubset(raw):
            return pd.DataFrame()
        rows = raw.loc[raw.secid.eq(secid) & pd.to_numeric(raw.f_ann_date, errors='coerce').eq(day)]
        if 'end_date' in rows:
            rows = rows.loc[pd.to_numeric(rows.end_date, errors='coerce').eq(period)]
        flags = pd.to_numeric(rows.update_flag, errors='coerce')
        if flags.isna().any() or flags.ge(99).any():
            return pd.DataFrame()
        return rows.loc[flags.eq(flags.max()), columns].drop_duplicates()

    old, rows = top(previous), top(current)
    if (len(old) != 1 or len(rows) != 2 or rows.isna().any().any()
            or len(rows[identity].drop_duplicates()) != 1
            or not rows.comp_type.astype(str).eq('1').all() or not rows.report_type.astype(str).eq('1').all()
            or len(rows[amounts].drop_duplicates()) != 2):
        return None
    dates = pd.to_numeric(rows.ann_date, errors='coerce')
    if not dates.between(period, day).all() or dates.nunique() != 2 or dates.max() != day:
        return None
    late = rows.loc[dates.eq(day)].iloc[0]
    if any(str(old.iloc[0][c]) != str(late[c]) for c in ('ts_code', 'comp_type', 'report_type', 'ann_date')):
        return None
    numeric = [*EARNINGS_EVIDENCE[1:], *amounts]
    if not np.allclose(old.iloc[0][numeric].astype(float), late[numeric].astype(float), rtol=0, atol=.005):
        return None
    spread = rows.ebitda - rows.ebit
    dep = _same_disclosure(cash, rows.assign(secid=secid, ann_date=day, end_date=period), DEPRECIATION,
                           optional=('use_right_asset_dep',))
    if dep is None or dep.lt(0).any():
        return None
    three = dep[list(DEPRECIATION)].sum()
    if not any(total > 0 and spread.sub(total).abs().le(.005).all() for total in (three, dep.sum())):
        return None
    return float(late.ebit), float(late.ebitda)


def _events(access: fin.FDataAccess, period: int, ids: tuple[int, ...], field: str = '') -> set[int]:
    raw = access.get(period, access.SINGLE_TYPE)
    days: set[int] = set()
    if not raw.empty and access.ANN_DATA_COL in raw:
        dates = raw.loc[raw.secid.isin(ids), access.ANN_DATA_COL]
        days.update(map(int, pd.to_numeric(dates, errors='coerce').dropna()))
    if field and access.supplements is not None:
        extra = access.supplements.field_rows(access.SINGLE_TYPE, field, (period,))
        if not extra.empty:
            days.update(map(int, extra.loc[extra.secid.isin(ids), 'ann_date']))
    if access.supplements is not None and access.supplements.recovered is not None:
        days.update(access.supplements.recovered.events(access.SINGLE_TYPE, (period,), ids))
    return days


def _dependencies(table: str, field: str, secid: int, period: int, ids: tuple[int, ...]) -> set[int]:
    if table == 'income' and field in ('ebit', 'ebitda'):
        return _events(fin.CF, period, ids)
    if table != 'indicator' or not (source := statement_for(field)):
        return set()
    days = _events(fin._STATEMENTS[source], period, ids)
    if field == 'roic':
        annual = (period // 10000 - 1) * 10000 + 1231
        transition = fin.INDI.supplements.issuer_transition(secid, annual) if fin.INDI.supplements else None
        opening_ids = transition[:2] if transition else ids
        if transition:
            days.add(transition[2])
        days.update(_events(fin.INDI, annual, opening_ids, 'invest_capital'))
        days.update(_events(fin.BS, annual, opening_ids))
        days.update(_events(fin.BS, period, ids))
        days.update(_events(fin.INDI, period, ids, 'invest_capital'))
    return days


def review_disclosure(table: str, field: str, secid: int, period: int, day: int) -> dict[str, object]:
    """Collect evidence only. A numerical PIT result alone cannot close a conflict."""
    access = fin.INDI if table == 'indicator' else fin._STATEMENTS[table]
    legacy = (table, field) == ('cashflow', '_free_cash_inputs')
    source = 'rd_exp' if field == 'core_rd_exp' else field
    raw = access.get(period, table)
    if (raw.empty or not {'secid', access.ANN_DATA_COL, 'update_flag'}.issubset(raw)
            or (not legacy and source not in raw)):
        return {'status': 'source_missing', 'rows': []}
    supplements = access.supplements
    transition = supplements.issuer_transition(secid, period) if supplements is not None else None
    ids = transition[:2] if transition else (secid,)
    dates = {day}
    if transition:
        dates.add(transition[2])
    if supplements is not None:
        if supplements.recovered is not None:
            dates.update(supplements.recovered.events(table, (period,), ids))
        extra = supplements.field_rows(table, source, (period,))
        if not extra.empty:
            dates.update(map(int, extra.loc[extra.secid.isin(ids), 'ann_date']))

    # Keep the historical status comparable while recording later changes
    # in protection independently, including changes to opening capital.
    original = dates | {_previous(date) for date in dates}
    if table == 'income' and field in ('ebit', 'ebitda'):
        start = earnings_review().effective.get(f'{table}/{field}/{secid}/{period}/{day}')
        if start is not None:
            dates.add(start)
    if (table, field) in {('income', 'ebit'), ('income', 'ebitda'), ('indicator', 'roic'),
                          ('indicator', 'invest_capital'), ('indicator', 'cash_ratio')}:
        events = _events(access, period, ids) | _dependencies(table, field, secid, period, ids)
        dates.update(event for event in events if event > day)
    earnings = table == 'income' and field in ('ebit', 'ebitda')
    fields = (('ebit', 'ebitda', *EARNINGS_EVIDENCE, 'other_bus_cost', 'assets_impair_loss', 'fin_exp_int_exp')
              if earnings else (source,))
    evidence = _source_rows(raw, ids, access.ANN_DATA_COL, day, CASH_FIELDS if legacy else fields)
    snapshots: dict[str, _Snapshot] = {}
    cutoffs = sorted(dates | {_previous(date) for date in dates})
    if legacy:
        cash, income, _ = fin._free_cash_inputs(period)
        cash = cash.loc[cash.secid.isin(ids)]
        income = income.loc[income.secid.isin(ids)]
    else:
        rows = fin._prepare_filings(access, (period,), table, field)
        rows = rows.loc[rows.secid.isin(ids)]
    for cutoff in cutoffs:
        code = transition[int(cutoff >= transition[2])] if transition else secid
        if legacy:
            amounts = fin._free_cash_filing(cash, CASH_FIELDS, cutoff)
            profit = fin._free_cash_filing(income, INCOME_FIELDS, cutoff)
            result = free_cash_flow(amounts, profit)
        else:
            with fin.financial_conflict_context(boundary=cutoff):
                result = fin._select_pit_rows(rows, field, cutoff, table)
        snapshots[str(cutoff)] = _snapshot(result, (code, period))
    current = snapshots[str(day)]
    if any(snapshots[str(date)]['blocked'] for date in original):
        status = 'blocked'
    elif not evidence:
        status = 'version_missing'
    elif not current['values'] or None in current['values'].values():
        status = 'missing'
    else:
        status = 'observed'
    review: dict[str, object] = {'status': status, 'rows': evidence, 'pit': snapshots}
    review['blocked_days'] = [int(date) for date, snap in snapshots.items() if snap['blocked']]
    if legacy:
        review['income_rows'] = _source_rows(fin.IS.get(period, 'income'), ids, 'f_ann_date', day, INCOME_FIELDS)
    elif earnings:
        review['cashflow_rows'] = _source_rows(fin.CF.get(period, 'cashflow'), ids, 'f_ann_date', day,
                                               (*DEPRECIATION, 'use_right_asset_dep', 'prov_depr_assets'))
    return review
