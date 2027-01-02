"""Remove verified stale carry rows after the Beijing ticker change."""
from __future__ import annotations

__all__ = ['prepare_daily', 'run']

import sqlite3
from contextlib import closing
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.util.prices.adjusted import PRICE_COLS, price_lock
from src.data.util.prices.factors import effective_factors
from src.ops.maintenance_stages import StageReports, namespace, progress, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH
from src.proj.db.io.dataframe import dfIOHandler
from src.proj.db.io.output_lock import output_lock

_REVISION = 'market_ticker_alias_v1'
_OLD, _CURRENT = 837821, 920821
_ANCHOR, _FIRST, _LAST = 20250930, 20251009, 20261218
# The bundled calendar predates five closures in the verified repair interval.
_EXTRA_CLOSURES = frozenset({20260102, 20260223, 20260406, 20260504, 20260505})
_LABEL_WINDOWS = {
    3: (20261113, 20261214),
    5: (20261111, 20261210),
    10: (20261104, 20261203),
    20: (20261021, 20261119),
}


class _MissingSource(FileNotFoundError):
    """An occupied repair partition needs a source another updater can supply."""

    def __init__(self, source: str, key: str, day: int) -> None:
        super().__init__(f'Missing ticker repair source {source}/{key}/{day}')
        self.target = (source, key, day)


def _raw(path: Path) -> pd.DataFrame:
    # Raw IDs distinguish the discontinued carry row from the live quote.
    frame = dfIOHandler.load_pandas(path, missing_ok=False)
    if 'secid' in frame.columns:
        return frame.set_index('secid')
    if frame.index.name == 'secid':
        return frame
    raise ValueError(f'{path}: expected a secid column or index')


def _read(source: str, key: str, day: int) -> pd.DataFrame:
    path = DB.path(source, key, day)
    if not path.is_file():
        raise _MissingSource(source, key, day)
    frame = _raw(path)
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f'{source}/{key}/{day}: duplicate or missing raw securities')
    return frame


def _same(actual: pd.Series, expected: pd.Series, context: str) -> None:
    values = expected.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.allclose(
        actual.to_numpy(dtype=float), values, rtol=1e-10, atol=1e-12,
    ):
        raise ValueError(f'{context}: stored row differs from its verified source')


def _row(frame: pd.DataFrame, secid: int) -> pd.Series:
    row = frame.loc[secid]
    if not isinstance(row, pd.Series):
        raise ValueError(f'Multiple raw rows for {secid}')
    return row


def _sessions(start: int, end: int, count: int) -> list[int]:
    dates = [int(day) for day in CALENDAR.range(start, end, 'td', until_today=False) if day not in _EXTRA_CLOSURES]
    if len(dates) != count or dates[0] != start or dates[-1] != end:
        raise ValueError(f'Unexpected trading calendar for repair window {start}..{end}')
    return dates


def _remove_carry(frame: pd.DataFrame, expected: pd.Series, stale: pd.Series,
                  context: str) -> pd.DataFrame | None:
    _same(_row(frame, _CURRENT)[list(expected.index)], expected, context)
    has_carry = _OLD in frame.index
    if has_carry:
        _same(_row(frame, _OLD)[list(stale.index)], stale, context)
    candidate = frame.drop(index=_OLD, errors='ignore').reset_index()
    if DB.secid2secid(candidate.secid).duplicated().any():
        raise ValueError(f'{context}: additional mapped duplicates require review')
    return candidate if has_carry else None


def _publish(ledger: Repair, frame: pd.DataFrame, source: str, key: str, day: int,
             expected: pd.Series, stale: pd.Series) -> None:
    if (candidate := _remove_carry(frame, expected, stale, f'{key}/{day}')) is not None:
        ledger.publish(candidate, source, key, day, guard=False)


def _quote_prices(day: int) -> pd.Series:
    quotes = _read('trade', 'day', day)
    eligible = [_OLD, _CURRENT] if day == _ANCHOR else [_CURRENT]
    matches = quotes.index.intersection(eligible)
    if len(matches) != 1 or (day != _ANCHOR and _OLD in quotes.index):
        raise ValueError(f'trade/day/{day}: expected one verified ticker quote')
    row = _row(quotes, int(matches[0]))
    # The raw ticker is evidence above. Only use its canonical identity when
    # looking for a factor from a prior trading session.
    current = quotes.loc[matches, ['adjfactor']].reset_index()
    current['secid'] = DB.secid2secid(current.secid)
    factor = effective_factors(current, day).iloc[0]
    return row[list(PRICE_COLS)].astype(float) * float(factor)


def _version(path: Path) -> list[int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _prices(ledger: Repair) -> None:
    @cache
    def anchor() -> pd.Series:
        try:
            boundary = _read('trade', 'adjprice', _ANCHOR)
        except _MissingSource:
            # Verify only this traded row. Rebuilding a missing price chain
            # here could publish unrelated dates before the frozen window.
            return _quote_prices(_ANCHOR)
        anchors = boundary.loc[boundary.index.isin([_OLD, _CURRENT]), list(PRICE_COLS)]
        if len(anchors) != 1:
            raise ValueError(f'trade/adjprice/{_ANCHOR}: expected one ticker anchor')
        return anchors.iloc[0]

    dates = _sessions(_FIRST, _LAST, 293)
    completed = 0
    for day in dates:
        path = DB.path('trade', 'adjprice', day)
        version = _version(path)
        if ledger.read('prices', str(day)) == {'version': version}:
            completed += int(version is not None)
            continue
        ledger.guard(stage='prices', item=str(day))
        with price_lock():
            if path.is_file():
                frame = _read('trade', 'adjprice', day)
                if _OLD in frame.index and _CURRENT in frame.index:
                    _publish(ledger, frame, 'trade', 'adjprice', day, _quote_prices(day), anchor())
            version = _version(path)
        ledger.mark('prices', str(day), {'version': version})
        completed += int(version is not None)
        progress(ledger.guard, completed, f'{completed}/{len(dates)} adjusted-price partitions verified')
    ledger.mark('prices', 'complete', {'partitions': completed})
    Logger.success(f'Market ticker alias repair verified {completed} adjusted-price partitions')


def _label_scope():
    for days, (start, end) in _LABEL_WINDOWS.items():
        dates = _sessions(start, end, 22)
        if days == 3:
            yield days, 'ret3_lag', {'rtn_lag1_3': 'close', 'rtn_lag1_3_open': 'open',
                                     'rtn_lag1_3_vwap': 'vwap'}, dates
        else:
            for price in ('open', 'vwap'):
                yield days, f'ret{days}_{price}', {f'rtn_{days}_{price}': price}, dates


def _labels(ledger: Repair) -> None:
    def prices(date: int) -> pd.Series:
        try:
            frame = _read('trade', 'adjprice', date)
        except _MissingSource:
            return _quote_prices(date)
        if _OLD in frame.index and _CURRENT in frame.index:
            raise ValueError(f'trade/adjprice/{date}: stale ticker still present')
        return _row(frame, _CURRENT if _CURRENT in frame.index else _OLD)[list(PRICE_COLS)]

    completed = 0
    for days, key, feature_prices, dates in _label_scope():
        for day in dates:
            item = f'{key}/{day}'
            path = DB.path('labels', key, day)
            version = _version(path)
            if ledger.read('labels', item) == {'version': version}:
                completed += int(version is not None)
                continue
            ledger.guard(stage='labels', item=item)
            if version is None:
                ledger.mark('labels', item, {'version': None})
                continue
            first = int(CALENDAR.td(day, 1))
            last = int(CALENDAR.td(first, days))
            with price_lock(), output_lock(path):
                if not path.is_file():
                    ledger.mark('labels', item, {'version': None})
                    continue
                frame = _read('labels', key, day)
                if _OLD in frame.index and _CURRENT in frame.index:
                    before, after = prices(first), prices(last)
                    expected = pd.Series({feature: after[price] / before[price] - 1
                                          for feature, price in feature_prices.items()})
                    _publish(ledger, frame, 'labels', key, day, expected, pd.Series(0., index=expected.index))
                version = _version(path)
            ledger.mark('labels', item, {'version': version})
            completed += 1
            progress(ledger.guard, completed, f'{completed} return-label partitions verified')
    ledger.mark('labels', 'complete', {'partitions': completed})
    Logger.success(f'Market ticker alias repair verified {completed} return-label partitions')


def _ledger_path() -> Path:
    return PATH.local / MACHINE.name / _REVISION / 'progress.sqlite'


def _has_carry(source: str, key: str, day: int) -> bool:
    path = DB.path(source, key, day)
    if not path.is_file():
        return False
    ids = _raw(path).index
    return _OLD in ids and _CURRENT in ids


def _has_frozen_carry() -> bool:
    return any(_has_carry('trade', 'adjprice', day) for day in _sessions(_FIRST, _LAST, 293)) or any(
        _has_carry('labels', key, day) for _, key, _, dates in _label_scope() for day in dates
    )


def _check_price_suffix(ledger: Repair) -> None:
    verified = ledger.receipts('suffix')
    for day in DB.dates('trade', 'adjprice').slice(_LAST + 1):
        day = int(day)
        path = DB.path('trade', 'adjprice', day)
        if verified.get(str(day)) == {'version': _version(path)}:
            continue
        with price_lock():
            if _has_carry('trade', 'adjprice', day):
                raise ValueError(f'trade/adjprice/{day}: ticker collision outside the frozen repair window')
            version = _version(path)
        ledger.mark('suffix', str(day), {'version': version})


def prepare_daily(date: int, *, allow_missing_sources: bool = False) -> bool:
    """Return whether daily readers can proceed without another repair check."""
    if date < _LAST:
        return True
    if not _ledger_path().is_file() and not _has_frozen_carry() and not DB.dates('trade', 'adjprice').slice(_LAST + 1):
        return True
    attempted: set[int] = set()
    while True:
        try:
            status, detail = run(lambda **_: None, 0.)
            break
        except _MissingSource as exc:
            if not allow_missing_sources:
                raise
            source, key, day = exc.target
            if (source, key) == ('trade', 'day') and day not in attempted and _has_carry('trade', 'adjprice', day):
                from src.data.download.tushare.task.t01_daily import DailyQuote

                attempted.add(day)
                DailyQuote().update_dates([day])
                continue
            Logger.warning(f'{exc}. Daily data update will try to fill the source.')
            return False
    if status != 'complete':
        raise RuntimeError(detail)
    return True


def _receipt_revision(guard, ledger: Repair, name: str) -> str:
    revision = namespace(guard, name, _REVISION)
    reporter = getattr(guard, 'stage_reports', None)
    if revision == _REVISION or not isinstance(reporter, StageReports) or reporter.scope is not None:
        return revision
    initial = ledger.read('contracts', name)
    if initial is None:
        contracts = reporter.job.stages or {}
        if reporter.job.revision == _REVISION and all(
            contracts.get(key, {}).get('revision') == 'v1'
            for key in ('prices', 'labels')
        ):
            ledger.mark('contracts', name, {'namespace': revision})
            initial = {'namespace': revision}
    return _REVISION if initial == {'namespace': revision} else revision


def _has_changed_target(ledger: Repair, name: str) -> bool:
    receipts = ledger.receipts(name, exclude='complete')
    if name == 'prices':
        return any(receipts.get(str(day)) != {'version': _version(DB.path('trade', 'adjprice', day))}
                   for day in _sessions(_FIRST, _LAST, 293))
    return any(receipts.get(f'{key}/{day}') != {'version': _version(DB.path('labels', key, day))}
               for _, key, _, dates in _label_scope() for day in dates)


def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the fixed quote and label repair using durable per-file receipts."""
    if DB.secid2secid(_OLD) != _CURRENT:
        raise ValueError('The verified security identity mapping is missing')
    checkpoints = _ledger_path()
    checkpoints.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(checkpoints)) as db:
        reserve = disk_reserve_gib() * (1 << 30)
        initial = Repair(db, guard, reserve, revision=_REVISION)
        def run_stage(name, work):
            revision = _receipt_revision(guard, initial, name)
            ledger = Repair(db, guard, reserve, revision=revision, scoped=revision != _REVISION)
            if ledger.read(name, 'complete') and _has_changed_target(ledger, name):
                work(ledger)
            return stage(guard, name, name, _REVISION, lambda: ledger.read(name, 'complete'), lambda: work(ledger))

        from src.data.loader import TRADE

        try:
            if not run_stage('prices', _prices):
                return 'waiting on data', 'prices verification incomplete'
        finally:
            TRADE.collections['adj'].clear()
        _check_price_suffix(initial)
        if not run_stage('labels', _labels):
            return 'waiting on data', 'labels verification incomplete'
    return 'complete', 'Verified adjusted prices and return labels for the 837821 to 920821 ticker change'
