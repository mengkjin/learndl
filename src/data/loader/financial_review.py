"""Replay a logged disclosure at its PIT boundaries without modifying source partitions."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from typing import TypedDict

import numpy as np
import pandas as pd

from . import financial_data as fin
from .financial_reconciliation import DEPRECIATION, EARNINGS_EVIDENCE
from .free_cash_flow import CASH_FIELDS, INCOME_FIELDS, free_cash_flow

__all__ = ['review_disclosure']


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
        extra = supplements.field_rows(table, source, (period,))
        if not extra.empty:
            dates.update(map(int, extra.loc[extra.secid.isin(ids), 'ann_date']))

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
            result = fin._select_pit_rows(rows, field, cutoff, table)
        snapshots[str(cutoff)] = _snapshot(result, (code, period))
    current = snapshots[str(day)]
    if any(snap['blocked'] for snap in snapshots.values()):
        status = 'blocked'
    elif not evidence:
        status = 'version_missing'
    elif not current['values'] or None in current['values'].values():
        status = 'missing'
    else:
        status = 'observed'
    review: dict[str, object] = {'status': status, 'rows': evidence, 'pit': snapshots}
    if legacy:
        review['income_rows'] = _source_rows(fin.IS.get(period, 'income'), ids, 'f_ann_date', day, INCOME_FIELDS)
    elif earnings:
        review['cashflow_rows'] = _source_rows(fin.CF.get(period, 'cashflow'), ids, 'f_ann_date', day,
                                               (*DEPRECIATION, 'use_right_asset_dep', 'prov_depr_assets'))
    return review
