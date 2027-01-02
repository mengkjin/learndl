"""Rebuild adjusted-price differences in memory without using any publishing or cache refresh API."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.proj import CALENDAR, DB
from src.shared.file_ops import atomic_bytes

from .adjusted import PRICE_COLS, calc_adjprice, first_date

__all__ = ['PriceTrial', 'price_trials', 'vendor_prices', 'save_trial']


def save_trial(root: Path, frame: pd.DataFrame) -> str:
    """Content-addressed, immutable evidence. A new source version never overwrites an old trial."""
    raw = frame.to_csv(index=False).encode()
    name = f'{sha256(raw).hexdigest()}.csv'
    path = root / name
    if not path.exists():
        atomic_bytes(path, raw, replace=False)
    if path.read_bytes() != raw:
        raise ValueError('Price trial digest conflict')
    return name


def vendor_prices(detail: pd.DataFrame, sessions: np.ndarray) -> pd.DataFrame:
    """Project both full versions on the same listing. Gaps carry prices, never create source quotes."""
    if detail.empty or not detail.index.is_unique or not detail.index.is_monotonic_increasing:
        raise ValueError('Invalid historical quote axis')
    if not detail.index.isin(sessions).all() or sessions[0] != detail.index[0] or sessions[-1] != detail.index[-1]:
        raise ValueError('Inconsistent trading calendar for factor trial')
    if detail.fresh.isna().any() or not np.isfinite(detail.fresh).all() or detail.fresh.le(0).any():
        raise ValueError('Incomplete vendor version')
    raw = detail.loc[:, list(PRICE_COLS)].astype(float)
    if not np.isfinite(raw.close).all() or raw.close.le(0).any():
        raise ValueError('Missing historical close')
    result = detail[['raw', 'original', 'effective', 'fresh', 'pctchange', 'effective_gap_pp', 'fresh_gap_pp',
                     'new_deviation']].reindex(sessions)
    result['quote_date'] = detail.index.to_series().reindex(sessions, method='ffill')
    result['carry'] = result.index != result.quote_date
    for name in ('effective', 'fresh'):
        values = raw.mul(detail[name], axis=0).reindex(sessions).ffill()
        result = result.join(values.add_prefix(name + '_'))
        result[name + '_return'] = values.close.pct_change(fill_method=None)
    return result.rename_axis('date').reset_index()


@dataclass
class PriceTrial:
    date: int
    delta: pd.DataFrame
    error: str = ''


def _panel(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=list(PRICE_COLS), index=pd.Index([], name='secid'), dtype=float)
    if frame.secid.isna().any() or not frame.secid.is_unique:
        raise ValueError('Ambiguous price identity')
    return frame.set_index('secid').loc[:, list(PRICE_COLS)].astype(float)


def _delta(day: int, candidate: pd.DataFrame, stored: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    current = _panel(candidate)
    old = _panel(stored)
    if current.empty or np.isinf(current.to_numpy()).any():
        raise ValueError('Invalid price trial')
    left, right = current.align(old, join='outer')
    same = np.isclose(left.to_numpy(), right.to_numpy(), equal_nan=True, rtol=1e-7, atol=1e-8)
    ids = left.index.take(np.flatnonzero(~same.all(axis=1)))
    result = right.loc[ids].add_prefix('stored_').join(left.loc[ids].add_prefix('candidate_'))
    if len(ids):
        result['date'] = day
        result['operation'] = np.where(~ids.isin(current.index), 'remove',
                                       np.where(ids.isin(old.index), 'replace', 'add'))
        prev = _panel(prior).close.reindex(ids)
        result['candidate_return'] = result.candidate_close.div(prev.where(prev.gt(0))) - 1
    return result.reset_index()


def price_trials(days: set[int], target: int) -> Iterator[PriceTrial]:
    """Check each requested date once. After any drift, propagate until the first matching session."""
    if not days:
        return
    sessions = CALENDAR.range(min(days), target, until_today=False)
    previous: pd.DataFrame | None = None
    propagate = False
    depth = 0
    for value in sessions:
        day = int(value)
        if day not in days and not propagate:
            previous = None
            continue
        depth = 0 if day in days else depth + 1
        if depth > 20:
            yield PriceTrial(day, pd.DataFrame(), 'manual_long_chain')
            propagate = False
            previous = None
            continue
        try:
            if previous is None:
                prior = int(CALENDAR.td(day, -1).as_int())
                previous = (DB.load('trade', 'adjprice', prior, missing_ok=False, vb_level='never')
                            if day != first_date() else pd.DataFrame())
            candidate = calc_adjprice(day, previous=previous)
            try:
                stored = DB.load('trade', 'adjprice', day, vb_level='never', missing_ok=True)
            except (OSError, ValueError):
                # Compare an unreadable partition as absent, never repair the DB here.
                stored = pd.DataFrame()
            delta = _delta(day, candidate, stored, previous)
            previous = candidate
            propagate = not delta.empty
        except Exception as exc:
            previous = None
            propagate = False
            yield PriceTrial(day, pd.DataFrame(), type(exc).__name__)
        else:
            yield PriceTrial(day, delta)
