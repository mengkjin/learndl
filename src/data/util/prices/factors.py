"""Resolve missing daily factors on the mapped security's own historical listing."""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.proj import CALENDAR, DB
from src.proj.db.io.snapshot import snapshot_read_path

__all__ = ['HISTORY_START', 'effective_factors']

HISTORY_START = 19970101


def _read_factor(day: int, sid: int) -> float | None:
    quotes = DB.load('trade', 'day', day, missing_ok=False, vb_level='never')
    if quotes.empty:
        raise ValueError(f'Empty factor history at {day}')
    match = quotes.loc[quotes.secid.eq(sid), 'adjfactor']
    if len(match) > 1:
        raise ValueError(f'Ambiguous factor history for {sid} at {day}')
    return None if match.empty or pd.isna(match.iloc[0]) else float(match.iloc[0])


@lru_cache(maxsize=16384)
def _versioned_factor(day: int, sid: int, path: Path, version: tuple[int, ...]) -> float | None:
    # Long runs without any anchor otherwise reread thousands of whole partitions per date.
    return _read_factor(day, sid)


def _historical_factor(day: int, sid: int) -> float | None:
    path = Path(snapshot_read_path(DB.path('trade', 'day', day)))
    try:
        stat = path.stat()
    except FileNotFoundError:
        return _read_factor(day, sid)
    return _versioned_factor(day, sid, path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def effective_factors(frame: pd.DataFrame, date: int | None = None, *,
                      observe_day: Callable[[int], None] | None = None) -> pd.Series:
    """Preserve quoted values, carrying only nulls. Input uses mapped IDs and actual quote rows.

    Check omitted trading sessions even for sparse input. Never take a later quote,
    a different listing, a stored adjusted price or a synthetic halt as an anchor.
    """
    values = frame.adjfactor.to_numpy(dtype=float, na_value=np.nan, copy=True)
    missing = np.isnan(values)
    if not missing.any():
        return pd.Series(values, index=frame.index, name='adjfactor', copy=False)
    if frame.secid.isna().any() or (date is None and ('date' not in frame or frame.date.isna().any())):
        raise ValueError('Missing security or quote date for factor lookup')
    days = frame.date.to_numpy(dtype=int) if date is None else np.full(len(frame), int(date))
    ids = frame.secid.to_numpy(dtype=int)
    if (days <= 0).any():
        raise ValueError('Invalid factor lookup keys')
    if days[missing].max() <= HISTORY_START:
        values[missing] = 1.
        return pd.Series(values, index=frame.index, name='adjfactor', copy=False)
    desc = DB.load('information', 'description', vb_level='never')
    if desc.empty or not {'secid', 'list_dt', 'delist_dt'}.issubset(desc.columns):
        raise ValueError('Missing listing intervals for factor history')
    sessions = CALENDAR.range(HISTORY_START, int(days[missing].max()), until_today=False)
    for sid in np.unique(ids[missing]):
        pos = np.flatnonzero(ids == sid)
        supplied = dict(zip(days[pos], pos, strict=True))
        if len(supplied) != len(pos):
            raise ValueError(f'Ambiguous factor dates for {sid}')
        intervals = desc.loc[desc.secid.eq(sid), ['list_dt', 'delist_dt']].fillna(0).to_numpy(int)
        gaps = pos[missing[pos]]
        for i in gaps[np.argsort(days[gaps])]:
            day = days[i]
            start = HISTORY_START
            if len(intervals):
                starts = [lo for lo, hi in intervals if lo <= day and (hi <= 0 or hi > day)]
                if not starts:
                    values[i] = 1.
                    continue
                start = max(start, max(starts))
            values[i] = 1.
            for t in reversed(sessions[sessions.searchsorted(start):sessions.searchsorted(day)]):
                if observe_day is not None:
                    observe_day(int(t))
                j = supplied.get(t)
                if j is None:
                    factor = _historical_factor(int(t), int(sid))
                else:
                    factor = values[j]
                if factor is not None and np.isfinite(factor) and factor > 0:
                    values[i] = factor
                    break
    return pd.Series(values, index=frame.index, name='adjfactor', copy=False)
