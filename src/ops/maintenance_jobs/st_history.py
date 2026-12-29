"""Repair effective ST history and its data products before reviewed financial replay."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import TypedDict

import pandas as pd

from src.data.update.custom.st import STUpdater
from src.data.util.st_history import STHistory
from src.data.util.stock_info import INFO, use_st_history
from src.ops.maintenance_stages import bounds, namespace, progress, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import checkpoint_item, show_progress
from src.proj import CALENDAR, DB, PATH, Logger
from src.proj.db.io.output_lock import output_lock

__all__ = ['run', 'verify_replay_source']

_REVISION = 'st_history_v1'


class _Receipt(TypedDict):
    output: str
    rows: int
    marked: int
    unknown: list[int]


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _scope(book: Repair) -> list[int]:
    start, end = bounds(book.guard, STUpdater.START_DATE, None)
    dates = book.read('scope', 'dates')
    if dates:
        start, end = dates[0], dates[-1]
    available = sorted(map(int, DB.dates('trade', 'day', start=start, end=end)))
    if not available:
        raise FileNotFoundError(f'No trade/day partitions for ST history from {start}')
    expected = dates or list(map(int, CALENDAR.range(start, end or available[-1], until_today=False)))
    if available != expected:
        gaps = sorted(set(expected).symmetric_difference(available))
        raise FileNotFoundError(f'Incomplete ST exchange calendar, check trade/day {gaps[:8]}')
    if not dates:
        book.mark('scope', 'dates', expected)
    return expected


def _status(book: Repair, dates: list[int], history: STHistory) -> None:
    receipts: dict[str, _Receipt] = book.receipts('status')
    unknown = 0
    for done, day in enumerate(dates, 1):
        item = str(day)
        checkpoint_item(book.guard, item)
        path = DB.path('exposure', 'st', day)
        receipt = receipts.get(item)
        with output_lock(path):
            before = _digest(path) if path.is_file() else None
            if not receipt or before != receipt['output']:
                expected = history.day(day)
                if before is None or not pd.read_feather(path).equals(expected):
                    if not book.read('writes', item):
                        book.mark('writes', item, dict(original=before))
                    book.publish(expected, 'exposure', 'st', day, guard=False)
                pd.testing.assert_frame_equal(pd.read_feather(path), expected, check_exact=True)
                pd.testing.assert_frame_equal(DB.load('exposure', 'st', day, missing_ok=False), expected,
                                              check_exact=True)
                receipt = _Receipt(output=_digest(path), rows=len(expected), marked=int(expected.st.sum()),
                                   unknown=expected.loc[expected.st.isna(), 'secid'].tolist())
                book.mark('status', item, dict(receipt))
        unknown += len(receipt['unknown'])
        show_progress(book.guard, 'status', done, len(dates), 'sessions', last_completed=item)
        if done % 25 == 0 or done == len(dates):
            progress(book.guard, done, f'{done}/{len(dates)} ST sessions verified through {day}, {unknown} unknown rows')
    Logger.info(f'ST history verified for {len(dates)} sessions, {unknown} unresolved stock-days', vb_level=0)


def _verify(book: Repair, dates: list[int], source: str) -> None:
    receipts: dict[str, _Receipt] = book.receipts('status')
    for day in dates:
        checkpoint_item(book.guard, f'verify/{day}')
        path = DB.path('exposure', 'st', day)
        if not path.is_file() or receipts.get(str(day), {}).get('output') != _digest(path):
            raise ValueError(f'ST partition changed after verification at {day}')
    if STHistory.load(dates[-1]).fingerprint(dates[-1]) != source:
        raise ValueError('ST inputs changed during maintenance, review the frozen date range')


def _execute(db: sqlite3.Connection, guard, reserve: int) -> tuple[str, str]:
    from src.ops.maintenance_jobs.st_microcap import market, microcap
    from src.ops.maintenance_jobs.st_universe import caches, universe

    def ledger(name: str) -> Repair:
        return Repair(db, guard, reserve, revision=namespace(guard, name, _REVISION), scoped=True)

    checkpoint_item(guard, 'ST calendar')
    book = ledger('status')
    dates = _scope(book)
    history = STHistory.load(dates[-1])
    source = history.fingerprint(dates[-1])
    manifest = dict(through=dates[-1], source=source)
    if book.read('scope', 'inputs') not in (None, manifest):
        return 'paused', 'Historical ST inputs changed. Review the source and revise the status stage before retrying'
    book.mark('scope', 'inputs', manifest)
    if not stage(guard, 'status', 'status', _REVISION, lambda: False, lambda: _status(book, dates, history)):
        return 'waiting on data', 'ST publication pending'
    _verify(book, dates, source)
    INFO.clear_all()
    try:
        with use_st_history(dates[-1], history=history, first_partition=dates[0]):
            for name, execute in (('universe', universe), ('caches', caches), ('microcap', microcap), ('market', market)):
                child = ledger(name)
                child.mark('scope', 'dates', dates)
                if not execute(child):
                    return 'waiting on data', child.block_wait_reason or f'ST {name} pending'
    finally:
        INFO.clear_all()
    _verify(book, dates, source)
    Repair(db, guard, reserve).mark(_REVISION, 'accepted', manifest)
    return 'complete', f'ST and downstream data verified for {len(dates)} sessions, {dates[0]}–{dates[-1]}'


def verify_replay_source(through: int, frozen: str) -> None:
    """Compare the isolated PIT scan with the source used by the completed live repair."""
    path = PATH.lc_machine / _REVISION / 'progress.sqlite'
    if not path.is_file():
        raise ValueError('ST history has not been accepted on this machine')
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        row = db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?', (_REVISION, 'accepted')).fetchone()
    if not row or (accepted := json.loads(row[0]))['through'] < through:
        raise ValueError(f'ST history does not cover reviewed replay through {through}')
    history = STHistory.load(accepted['through'])
    if history.fingerprint(accepted['through']) != accepted['source'] or history.fingerprint(through) != frozen:
        raise ValueError('ST sources differ between the completed repair, live data and frozen replay')


def run(guard, _slot: float) -> tuple[str, str]:
    """Use the local maintenance lease and keep the immutable v4 overlay untouched."""
    root = PATH.lc_machine / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        try:
            return _execute(db, guard, disk_reserve_gib() * (1 << 30))
        except FileNotFoundError as exc:
            return 'waiting on data', f'Incomplete ST repair inputs: {exc}'
