"""Build and verify only the reviewed BSE fields from the frozen offline vendor extract."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import TypedDict
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.ops.maintenance_jobs.financial_price_history import FIRST_PUBLICATION
from src.proj import CALENDAR, Logger, PATH
from diagnostics.history_202701.history_bse_sources import _LIST, _MAPPING, _SERVER, _read
from diagnostics.history_202701.history_bse_vendor import _FROZEN, _KEYS, _convert, _extract, _turnover, _validate
from diagnostics.history_202701.history_overlap_review import _unique, _verified

__all__ = ['build']

_EVIDENCE_SHA256 = '6853fa29a1552600c3ac8baeda1302a518a74eae45018dc98be3f41d5101deac'
_NEW = {920198: 430198, 920433: 836433, 920765: 834765}
_DAY = ('amount', 'volume', 'vwap', 'turn_tt', 'turn_fl', 'turn_fr', 'close', 'pctchange')
_VAL = ('turnover_rate', 'turnover_rate_f', 'close', 'total_mv', 'circ_mv', 'pe', 'pe_ttm', 'pb', 'ps', 'ps_ttm')
_DATES = (20211115, 20211116)
_FIELDS = dict[str, float | None]


class _Patch(TypedDict):
    before: _FIELDS | None
    after: _FIELDS
    control_sha256: str | None


class _Entry(TypedDict):
    date: int
    secid: int
    physical: int
    day: _Patch
    day_val: _Patch
    limits: _FIELDS


def _values(row: pd.Series) -> _FIELDS:
    return {str(k): None if pd.isna(v) else (float(v) or 0.) for k, v in row.items() if k != 'secid'}


def _patch(prior: pd.Series | None, fresh: pd.Series, allowed: tuple[str, ...]) -> _Patch:
    new = _values(fresh)
    if prior is None:
        # Historical dividend yields require their own evidence and availability review.
        for key in ('dv_ratio', 'dv_ttm'):
            if key in new:
                new[key] = None
        return _Patch(before=None, after=new, control_sha256=None)
    old = _values(prior)
    if new.keys() != old.keys():
        raise ValueError('Unexpected BSE schema change')
    digest = sha256(json.dumps(old, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    keys = [k for k in allowed if old[k] != new[k]]
    if not keys or any(old[k] is None or new[k] is None for k in keys):
        raise ValueError('Missing or non-comparable BSE correction')
    return _Patch(before={k: old[k] for k in keys}, after={k: new[k] for k in keys}, control_sha256=digest)


def _load(folder: Path, codes: list[int]) -> dict[str, pd.DataFrame]:
    dates = list(map(int, CALENDAR.range(20211026, 20211119, 'td', until_today=False)))
    inputs, parts = [], {}
    for key in _KEYS:
        frames = []
        for sid in codes:
            frame, meta = _extract(folder, key, f'{sid}.BJ', dates)
            inputs.append(meta)
            if not frame.empty:
                frames.append(frame)
        parts[key] = pd.concat(frames, ignore_index=True)
    manifest = json.dumps(dict(inputs=inputs, original=_SERVER, mapping=_MAPPING, listing=_LIST, approved=False),
                          indent=2).encode()
    if sha256(manifest).hexdigest() != _FROZEN:
        raise ValueError('BSE vendor input digests changed')
    return parts


def _entries(date: int, parts: dict[str, pd.DataFrame], old: dict[tuple[str, int], pd.DataFrame],
             published: pd.DataFrame) -> list[_Entry]:
    prior_day = old['day', date]
    prior_val = old['day_val', date]
    raw_limits = old['day_limit', date]
    day, val = _convert(parts, date)
    limits = parts['stk_limit'].loc[lambda t: t.trade_date.eq(date)].copy()
    limits = limits.set_index(limits.ts_code.str[:6].astype(int))[['up_limit', 'down_limit']].sort_index()
    _validate(day, val, limits)
    if (date not in _DATES or len(day) != 78 or not day.index.equals(val.index)
            or not day.index.equals(limits.index) or not prior_day.index.equals(prior_val.index)
            or not prior_day.index.isin(day.index).all() or set(day.index.difference(prior_day.index)) != set(_NEW)
            or not day.index.isin(raw_limits.index).all()
            or not raw_limits.loc[day.index, limits.columns].eq(limits).all().all()
            or not raw_limits.loc[prior_day.index, 'secid'].eq(prior_day.secid).all()
            or not prior_day.secid.eq(prior_val.secid).all()
            or raw_limits.loc[list(_NEW), 'secid'].to_dict() != _NEW):
        raise ValueError(f'Inconsistent physical or mapped BSE universe at {date}')
    matched = published.loc[published.day.eq(date) & published.sid.isin(prior_day.index)].set_index('sid')
    if (len(matched) != 68 or not matched.index.is_unique
            or not prior_day.loc[matched.index, 'adjfactor'].eq(matched.fresh).all()
            or not prior_day.loc[matched.index, 'secid'].eq(matched.raw).all()):
        raise ValueError(f'Previously published factors changed at {date}')
    # Bind the new physical rows to the first available original quote after the gap.
    if not day.loc[list(_NEW), 'adjfactor'].eq(old['day', 20211117].loc[list(_NEW), 'adjfactor']).all():
        raise ValueError('Inconsistent BSE factor basis for missing rows')
    next_quotes = old['day', 20211117] if date == 20211116 else _convert(parts, 20211116)[0]
    if not day.close.eq(next_quotes.loc[day.index, 'preclose']).all():
        raise ValueError(f'Unresolved price chain at {date}')
    turns = _turnover(day, val, prior_val, date)
    bad = turns.loc[turns.mismatch]
    expected = set(prior_day.index) if date == 20211116 else set()
    for field in ('turnover_rate', 'turnover_rate_f'):
        stale = bad.loc[bad.field.eq(field)].set_index('secid')
        if (not stale.index.is_unique or set(stale.index) != expected or not stale.vendor.eq(stale.previous).all()
                or not stale.proposed.gt(stale.previous).all()):
            raise ValueError(f'Unexpected {field} conflicts at {date}')
        val.loc[stale.index, field] = stale.proposed
    if date == 20211116:
        overlap = day.loc[prior_day.index]
        if (not overlap.volume.gt(prior_day.volume).all() or not overlap.amount.gt(prior_day.amount).all()
                or not np.isclose((overlap.volume - prior_day.volume).sum() * 1000., 2234730, atol=1e-5, rtol=0)
                or not np.isclose((overlap.amount - prior_day.amount).sum() * 1000., 36339943, atol=1e-5, rtol=0)):
            raise ValueError('Unexpected BSE quantity correction')
    rows: list[_Entry] = []
    for sid in day.index:
        new = sid in _NEW
        if new or date == 20211116:
            rows.append(_Entry(date=date, secid=int(sid), physical=int(raw_limits.loc[[sid], 'secid'].item()),
                             day=_patch(None if new else prior_day.loc[sid], day.loc[sid], _DAY),
                             day_val=_patch(None if new else prior_val.loc[sid], val.loc[sid], _VAL),
                             limits=_values(raw_limits.loc[sid])))
    return rows


def build() -> bytes:
    """Generate deterministic controls and field deltas. Never access the live vendor or update a DB."""
    base = PATH.rslt_custom / 'history_governance'
    source = base / 'bse_sources'
    mapping = json.load(_verified(source / 'mapping.json', _MAPPING))
    old = _read(_verified(source / 'server.jsonl', _SERVER), mapping)
    desc = _unique(pd.read_csv(_verified(source / 'bse_listing.csv', _LIST)), ['secid'])
    parts = _load(base / 'bse_vendor', list(map(int, desc.index)))
    archive = PATH.rslt_custom / 'adjfactor_governance/20270101_first240/scope.zip'
    with ZipFile(_verified(archive, FIRST_PUBLICATION)) as bundle, bundle.open('day.csv') as data:
        published = pd.read_csv(data, float_precision='round_trip')
    rows = [row for date in _DATES for row in _entries(date, parts, old, published)]
    if (len(rows) != 81 or sum(len(r['day']['after']) + len(r['day_val']['after'])
                               for r in rows if r['day']['before'] is not None) != 1158):
        raise ValueError('Unexpected BSE correction count')
    book = dict(version='bse_202111_v1', available_from=20270102, manifest_sha256=_FROZEN,
                mapping_sha256=_MAPPING, server_sha256=_SERVER, rows=rows)
    content = (json.dumps(book, indent=2, allow_nan=False) + '\n').encode()
    if sha256(content).hexdigest() != _EVIDENCE_SHA256:
        raise ValueError('BSE reconstruction differs from the historical audit')
    return content


if __name__ == '__main__':
    Logger.stdout(f'Historical BSE evidence verified: {sha256(build()).hexdigest()}')
