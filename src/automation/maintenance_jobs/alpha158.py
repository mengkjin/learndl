"""Backfill daily Alpha158 exposures on a frozen trading calendar."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
from stat import S_ISREG
from typing import TypedDict

from src.automation.maintenance_stages import bounds, namespace, progress, receipt_revisions, stage
from src.automation.nightly_factor_repair import Repair
from src.automation.nightly_maintenance import disk_reserve_gib
from src.automation.scheduling.data_maintenance import checkpoint_item, show_progress
from src.data.update.custom.alpha158 import Alpha158Updater
from src.proj import CALENDAR, DB, MACHINE, PATH

__all__ = ['run']

_REVISION = 'alpha158_daily_v1'


class _Manifest(TypedDict):
    dates: list[int]
    revision: str


def _targets(plan: Repair, revision: str) -> _Manifest | None:
    start, end = bounds(plan.guard, Alpha158Updater.START_DATE, None)
    scope = 'manifest' if end is None else f'manifest/{start}-{end}'
    available = Alpha158Updater.available_end()
    manifest: _Manifest | None = plan.read('scope', scope)
    if manifest is not None:
        return manifest if manifest['dates'][-1] <= available else None
    if available < start:
        return None
    # Keep gaps in trade/day in the plan. The updater requires complete warm-up
    # and observation windows and will defer a missing partition until it arrives.
    dates = list(map(int, CALENDAR.range(start, end or available, until_today=False)))
    if not dates or dates[-1] > available:
        return None
    manifest = _Manifest(dates=dates, revision=revision)
    plan.mark('scope', scope, dict(manifest))
    return manifest


def _path(day: int) -> Path:
    return DB.path(Alpha158Updater.DB_SRC, Alpha158Updater.DB_KEY, day)


def _fingerprint(day: int) -> list[int]:
    try:
        info = _path(day).stat()
    except FileNotFoundError:
        return []
    if not S_ISREG(info.st_mode) or not info.st_size:
        return []
    return [info.st_ino, info.st_size, info.st_mtime_ns]


def _values(ledger: Repair, manifest: _Manifest) -> None:
    guard = ledger.guard
    dates = manifest['dates']
    # A changed calculation contract can keep exactly the same Feather schema.
    overwrite = ledger.revision != manifest['revision']
    receipts = ledger.receipts('values', exclude='complete')
    pending: dict[int, list[int]] = defaultdict(list)
    done = 0
    for day in dates:
        receipt = receipts.get(str(day))
        if receipt:
            checkpoint_item(guard, f'verify/{day}')
            if receipt == _fingerprint(day):
                done += 1
                continue
        pending[day // 10000].append(day)
    total = len(dates)
    show_progress(guard, 'alpha158', done, total, 'dates')
    if done:
        progress(guard, done, f'{done}/{total} Alpha158 dates verified')

    def checkpoint(day: int) -> None:
        checkpoint_item(guard, str(day))
        # Default wave of four workers × four dates, allowing 4 MiB per daily panel.
        ledger.check_space(_path(day).parent, 16 * (4 << 20), operation=f'Alpha158 backfill {day}')

    for year in sorted(pending, reverse=True):
        remaining = set(pending[year])
        for day in Alpha158Updater.iter_backfill(pending[year], overwrite=overwrite, checkpoint=checkpoint):
            # The updater yields only after all writers in this batch have exited.
            if day not in remaining:
                raise RuntimeError(f'Unexpected Alpha158 completion for {day}')
            receipt = _fingerprint(day)
            if not receipt:
                raise RuntimeError(f'Alpha158 publication missing for {day}')
            ledger.mark('values', str(day), receipt)
            remaining.remove(day)
            done += 1
            show_progress(guard, 'alpha158', done, total, 'dates', last_completed=str(day))
            progress(guard, done, f'{done}/{total} Alpha158 dates persisted, last recorded {day}')
        if remaining:
            raise RuntimeError(f'Alpha158 backfill omitted {len(remaining)} dates starting at {min(remaining)}')
    ledger.mark('values', 'complete')


def _execute(db: sqlite3.Connection, guard, reserve: int) -> tuple[str, str]:
    checkpoint_item(guard, 'Alpha158 calendar')
    revision = namespace(guard, 'values', _REVISION)
    manifest = _targets(Repair(db, guard, reserve, revision=_REVISION), revision)
    if manifest is None:
        return 'waiting on data', 'No complete Alpha158 calendar range available from trade/day'
    ledger = Repair(db, guard, reserve, revision=revision, scoped=True,
                    prior_revisions=receipt_revisions(guard, _REVISION, contract='values'))
    try:
        finished = stage(guard, 'values', 'values', _REVISION, lambda: ledger.read('values', 'complete'),
                         lambda: _values(ledger, manifest))
    except FileNotFoundError as exc:
        return 'waiting on data', f'Alpha158 source unavailable for {exc}'
    if not finished:
        return 'waiting on data', 'Alpha158 publication pending'
    dates = manifest['dates']
    return 'complete', f'Alpha158 verified for {len(dates)} trading dates from {dates[0]} to {dates[-1]}'


def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the one-time local Alpha158 history, leaving subsequent dates to daily updates."""
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(db, guard, disk_reserve_gib() * (1 << 30))
