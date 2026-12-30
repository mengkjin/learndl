"""Index frozen PIT selections by issuer interval for isolated financial factor workers."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import override

import numpy as np
import pandas as pd

from src.proj import CALENDAR

from . import financial_data as fin
from . import financial_pit as pit
from .financial_timeline import StatementInterval, _canonical, statement_intervals
from .financial_supplements import FinancialSupplements
from .financial_versions import FinancialVersions

__all__ = ['replay_windows']

_KEYS = ['secid', 'end_date']


@dataclass(frozen=True)
class _Wave(pit.FinancialPIT):
    """Run the normal whole-row selector on one preflight event per independent issuer."""

    view: pit.FinancialPIT
    batch: StatementInterval
    prepared: pd.DataFrame
    reviewed: pd.DataFrame
    field_codes: frozenset[int]

    @override
    def observations(self, table: str, period: int, asof: int, *, include_superseded: bool = False) -> pd.DataFrame:
        if not include_superseded:
            return self.batch.rows
        starts = self.batch.events.start
        owners = _canonical(self.view, self.prepared, period)
        ordinary = self.prepared.loc[self.prepared.available_date.le(owners.map(starts))
                                     & self.prepared['_vendor_digest'].isna()]
        codes = pd.Series(owners.to_numpy(), index=self.prepared.secid)
        codes = codes.loc[~codes.index.duplicated()]
        prior = pit._without_preliminary(ordinary, period, codes.map(starts))
        if not self.reviewed.empty:
            days = _canonical(self.view, self.reviewed, period).map(starts)
            visible = self.reviewed.loc[self.reviewed.available_date.le(days)]
            if not visible.empty:
                prior = pd.concat([prior, visible], ignore_index=True)
        return prior.assign(secid=_canonical(self.view, prior, period))

    @override
    def resolve_peers(self, peers: pd.DataFrame, table: str, period: int,
                      asof: int | pd.Series) -> tuple[pd.DataFrame, list[pit.StatementProtection]]:
        return self.view.resolve_peers(peers, table, period, self.batch.events.start)

    @override
    def _review_fields(self, rows: pd.DataFrame, history: pd.DataFrame, table: str, period: int, asof: int, *,
                       general_exclusions: pd.Series | None = None) -> pd.DataFrame:
        # A field may create an otherwise missing statement. Evaluate only its owners at
        # their actual dates and discard unrelated synthetic rows added by the scalar API.
        supplements = self.supplements
        events = self.batch.events
        affected = events.loc[events.index.isin(self.field_codes)]
        if affected.empty or supplements is None:
            return rows
        pieces = [rows.loc[~rows.index.get_level_values('secid').isin(affected.index)]]
        for day, group in affected.groupby('start'):
            cutoff = int(str(day))
            keys = pd.DataFrame({'secid': group.index, 'end_date': period})
            aliases = supplements.alias(keys, cutoff).secid
            mapping = dict(zip(group.index, aliases))
            selected = rows.loc[rows.index.get_level_values('secid').isin(group.index)].rename(index=mapping, level=0)
            scope = history.loc[history.secid.isin(group.index)]
            veto = None if general_exclusions is None else general_exclusions.reindex(group.index).dropna().rename(mapping)
            updated = self.view._review_fields(selected, supplements.alias(scope, cutoff), table, period, cutoff,
                                               general_exclusions=veto)
            updated = updated.loc[updated.index.get_level_values('secid').isin(aliases)]
            if not updated.empty:
                pieces.append(updated.rename(index=dict(zip(aliases, group.index)), level=0))
        return pd.concat(pieces).sort_index()


@dataclass(frozen=True)
class _Window:
    frame: pd.DataFrame
    starts: np.ndarray
    stops: np.ndarray

    def at(self, day: int) -> pd.DataFrame:
        return self.frame.iloc[np.flatnonzero((self.starts <= day) & (day < self.stops))]


def _compile(view: pit.FinancialPIT, table: str, period: int, general: bool,
             checkpoint: Callable[[], None]) -> _Window | None:
    prepared = (pit._PREPARED.get() or pit.statement_history)(table, period, view.versions, view.supplements)
    reviewed = (pit._HISTORY.get() or pit._reviewed_history)(table, period, view.versions, view.supplements)
    codes: set[int] = set()
    if view.supplements is not None:
        for field in view.supplements.filing_fields(table, period):
            extra = view.supplements.field_rows(table, field, (period,))
            codes.update(map(int, _canonical(view, extra, period)))
    frames: list[pd.DataFrame] = []
    for batch in statement_intervals(view, table, period, 99991231):
        checkpoint()
        if batch.evidence:
            return None
        wave = _Wave(view.versions, view.supplements, view, batch, prepared, reviewed, frozenset(codes))
        selected, ties = wave._statement(table, period, int(batch.events.start.max()), general)
        if not ties.empty:
            # Keep the scalar conflict archive, including the original as-of day and candidates.
            return None
        if selected.empty:
            continue
        owners = selected.index.get_level_values('secid')
        dates = batch.events.loc[owners]
        data = selected.reset_index()
        data.attrs.clear()
        data['_start'] = dates.start.to_numpy(dtype=int)
        data['_stop'] = dates['next'].to_numpy(dtype=int, na_value=100000000)
        if view.supplements is not None:
            early = view.supplements.alias(data[_KEYS], 0).secid
            for code in data.loc[early.ne(data.secid), 'secid']:
                transition = view.supplements.issuer_transition(int(code), period)
                if transition is not None:
                    old, _, listed = transition
                    data.loc[data.secid.eq(code) & data._start.lt(listed), 'secid'] = old
        frames.append(data)
    if not frames:
        empty = prepared.iloc[:0].set_index(_KEYS)
        return _Window(empty, np.empty(0, dtype=int), np.empty(0, dtype=int))
    combined = pd.concat(frames, ignore_index=True).sort_values(['secid', '_start'])
    starts = combined.pop('_start').to_numpy(dtype=int)
    stops = combined.pop('_stop').to_numpy(dtype=int)
    return _Window(combined.set_index(_KEYS), starts, stops)



# Only these single-field ranking inputs are independent across issuers. In particular
# don't batch cross-sectional factors, change ratios, or transforms that inspect codes.
_RANK_INPUTS = {
    'equ@qtr': ('balance',), 'bs@money_cap@acc': ('balance',), 'bs@bond_payable@acc': ('balance',),
    'bs@total_liab@acc': ('balance',), 'ebit@ttm': ('income',), 'ebitda@ttm': ('income',),
    'sales@qtr': ('income',), 'sales@ttm': ('income',), 'npro@qtr': ('income',), 'npro@ttm': ('income',),
    'ncfo@qtr': ('cashflow',), 'ncfo@ttm': ('cashflow',), 'dedt@ttm': ('indicator',),
    'fcfe@qtr': ('cashflow', 'income'), 'fcfe@ttm': ('cashflow', 'income'),
}

type _Lookup = Callable[[str, int, bool], _Window | None]


@dataclass(frozen=True)
class _Series:
    codes: np.ndarray
    starts: np.ndarray
    stops: np.ndarray
    values: np.ndarray

    def at(self, day: int) -> pd.Series:
        visible = (self.starts <= day) & (day < self.stops)
        return pd.Series(self.values[visible], index=pd.Index(self.codes[visible], name='secid'))


def _quarter(view: pit.FinancialPIT, expression: str, method: fin.QtrMethod, quarter: int,
             window: _Lookup, checkpoint: Callable[[], None]) -> _Series | None:
    """Evaluate each distinct issuer state once with the original QTR, TTM and FCF formulas."""
    following = {331: 630, 630: 930, 930: 1231, 1231: 10331}
    end = quarter // 10000 * 10000 + following[quarter % 10000]
    general = expression.startswith('fcfe@')
    # Include the longest single-observation warm-up. The selector below rejects
    # unplanned periods so changes to the underlying request cannot silently lose rows.
    if _RANK_INPUTS[expression] == ('balance',):
        depth = 7
    elif general or expression == 'ebit@ttm':
        depth = 11
    elif expression == 'ebitda@ttm':
        depth = 14
    else:
        depth = 17
    periods = CALENDAR.qe_trailing(quarter, depth)
    parts: dict[tuple[str, int], _Window] = {}
    entries: list[np.ndarray] = []
    for table in _RANK_INPUTS[expression]:
        for period in periods:
            if general and period < fin.FREE_CASH_FLOW_START:
                continue
            source = window(table, int(period), general)
            if source is None:
                return None
            parts[table, int(period)] = source
            code = source.frame.index.get_level_values('secid').to_numpy(dtype=np.int64)
            overlap = (source.starts < end) & (source.stops > quarter)
            entries.append(code[overlap] * _RADIX + np.maximum(source.starts[overlap], quarter))
            expired = (source.stops > quarter) & (source.stops < end)
            entries.append(code[expired] * _RADIX + source.stops[expired])
    if not entries:
        return None
    ids = np.unique(np.concatenate(entries))
    codes, starts = np.divmod(ids, _RADIX)
    stops = np.full_like(starts, end)
    stops[:-1] = np.where(codes[:-1] == codes[1:], starts[1:], end)

    def events(policy: pit.FinancialPIT, table: str, period: int, day: int,
               general_only: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        if policy != view or general_only != general or day != quarter:
            raise ValueError('Unexpected financial selection while materializing issuer events')
        block = parts[table, period]
        base = block.frame.index.get_level_values('secid').to_numpy(dtype=np.int64) * _RADIX
        # Stack only intervals that intersect this quarter. Give each issuer and
        # cutoff a private group number for the existing per-security transforms.
        left = ids.searchsorted(base + block.starts)
        right = ids.searchsorted(base + block.stops)
        count = right - left
        rows = block.frame.iloc[np.repeat(np.arange(len(count)), count)]
        groups = np.arange(count.sum()) + np.repeat(left - (count.cumsum() - count), count)
        rows.index = pd.MultiIndex.from_arrays([groups, np.full(len(groups), period)], names=_KEYS)
        return rows, pd.DataFrame(columns=_KEYS)

    token = pit._SELECTED.set(events)
    # An ordinary point cache is keyed by trading date. A batch has different
    # groups, so its intermediate calculated cash flows must never enter that cache.
    saved = fin._observation_cache.set(None)
    try:
        result = fin._latest_observation(expression, method, quarter)
    finally:
        fin._observation_cache.reset(saved)
        pit._SELECTED.reset(token)
    checkpoint()
    positions = result.index.to_numpy(dtype=int)
    return _Series(codes[positions], starts[positions], stops[positions], result.to_numpy())


_RADIX = 100_000_001


@contextmanager
def replay_windows(checkpoint: Callable[[], None]) -> Iterator[None]:
    """Keep all state local to one admitted worker, never across policy or input changes."""
    view = fin._reviewed_pit()
    if view is None:
        yield
        return

    # Several overlapping QTR/TTM windows across four tables and both statement modes.
    @lru_cache(maxsize=192)
    def window(table: str, period: int, general: bool) -> _Window | None:
        return _compile(view, table, period, general, checkpoint)

    @lru_cache(maxsize=80)
    def select(policy: pit.FinancialPIT, table: str, period: int, day: int,
               general: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        if policy == view:
            indexed = window(table, period, general)
            if indexed is not None:
                return indexed.at(day), pd.DataFrame(columns=_KEYS)
        return policy._statement(table, period, day, general)

    cache = fin._observation_cache.get()
    if cache is None:
        raise RuntimeError('A financial observation cache is required for the replay')
    original = cache[0]

    @lru_cache(maxsize=224)
    def panel(expression: str, method: fin.QtrMethod, quarter: int) -> _Series | None:
        return _quarter(view, expression, method, quarter, window, checkpoint)

    @lru_cache(maxsize=256)
    def disclosure(table: str, period: int) -> frozenset[int]:
        return frozenset(view.dates(table, period))

    @lru_cache(maxsize=96)
    def dates_for(access: fin.FDataAccess, periods: tuple[int, ...]) -> np.ndarray:
        events = set(periods)
        for period in periods:
            events.update(disclosure(access.SINGLE_TYPE, period))
        return np.asarray(sorted(events), dtype=int)

    @lru_cache(maxsize=1024)
    def ranked(expression: str, method: fin.QtrMethod, day: int) -> pd.Series:
        if expression in _RANK_INPUTS and method == 'diff':
            dates = CALENDAR.qe_trailing(day, 1)
            if len(dates):
                values = panel(expression, method, int(dates[-1]))
                if values is not None:
                    return values.at(day)
        return original(expression, method, day)

    def snapshot(expression: str, method: fin.QtrMethod, day: int) -> pd.Series:
        if fin._reviewed_pit() != view:
            return fin._latest_observation(expression, method, day)
        return ranked(expression, method, day)

    def dates(access: fin.FDataAccess, periods: tuple[int, ...]) -> np.ndarray:
        if fin._reviewed_pit() != view:
            return fin._disclosure_dates(access, periods)
        return dates_for(access, periods)

    # Audit histories are small but expensive to reconstruct. Keep only their own
    # buffers, not an empty slice retaining every column of an entire input partition.
    @lru_cache(maxsize=160)
    def history(table: str, period: int, versions: FinancialVersions,
                supplements: FinancialSupplements | None) -> pd.DataFrame:
        result = pit._reviewed_history(table, period, versions, supplements)
        return result.copy() if result.empty else result

    history_token = pit._HISTORY.set(history)
    saved = fin._observation_cache.set((snapshot, dates, *cache[2:]))
    token = pit._SELECTED.set(select)
    try:
        yield
    finally:
        pit._SELECTED.reset(token)
        fin._observation_cache.reset(saved)
        pit._HISTORY.reset(history_token)
        history.cache_clear()
        ranked.cache_clear()
        dates_for.cache_clear()
        disclosure.cache_clear()
        panel.cache_clear()
        select.cache_clear()
        window.cache_clear()
