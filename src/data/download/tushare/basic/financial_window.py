"""Reuse verified daily report-period downloads without advancing a disclosure or audit cursor."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
from pathlib import Path

import pandas as pd

from src.proj import DB, Logger, MACHINE, PATH
from src.shared.file_ops import atomic_json

from .financial_history import snapshot_identity

__all__ = ['daily_windows', 'in_daily_window', 'reuse_window', 'record_download', 'current_snapshot', 'finish_downloads']


@dataclass
class _Batch:
    cutoff: int
    on_complete: Callable[[], None] | None = None
    recent: dict[tuple[str, int], tuple[list[int], pd.DataFrame]] = field(default_factory=dict)


_CURRENT: ContextVar[_Batch | None] = ContextVar('financial_window', default=None)


@contextmanager
def daily_windows(cutoff: int, *, on_complete: Callable[[], None] | None = None):
    """Scope in-memory reuse to the ordinary window, event reconciliation and audit of one daily run."""
    token = _CURRENT.set(_Batch(cutoff, on_complete))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def in_daily_window() -> bool:
    return _CURRENT.get() is not None


def finish_downloads() -> None:
    """Release the raw downloads and hand off to the daily report before unrelated fetchers."""
    batch = _CURRENT.get()
    if batch is not None and batch.on_complete is not None:
        batch.recent.clear()
        batch.on_complete()


def _receipt(table: str, period: int) -> Path:
    return PATH.local / MACHINE.name / 'financial_disclosures' / 'windows' / table / f'{period}.json'


def _identity(path: Path) -> list[int]:
    identity = snapshot_identity(path)
    return list(identity) if identity is not None else []


def _future_auxiliary(table: str, period: int, cutoff: int) -> bool:
    return period > cutoff and table in ('disclosure', 'forecast', 'express')


def reuse_window(table: str, period: int) -> bool:
    """A changed, missing or rolled-back partition always invalidates the ordinary-window receipt."""
    batch = _CURRENT.get()
    if batch is None:
        return False
    path = DB.DBPath('financial', table).path_exact(period)
    try:
        data = json.loads(_receipt(table, period).read_bytes())
        identity = _identity(path)
        if not identity and not _future_auxiliary(table, period, batch.cutoff):
            return False
        return data == dict(cutoff=batch.cutoff, table=table, period=period, identity=identity)
    except FileNotFoundError:
        return False
    except (ValueError, OSError) as exc:
        Logger.warning(f'Financial receipt unavailable for {table}/{period}: {type(exc).__name__}. Refreshing.')
        return False


def record_download(table: str, period: int, path: Path, rows: pd.DataFrame) -> None:
    """Called under the publication lock, also after an unchanged, fully verified response."""
    batch = _CURRENT.get()
    if batch is None:
        return
    try:
        identity = _identity(path)
        if rows.empty:
            if identity or not _future_auxiliary(table, period, batch.cutoff):
                return
        elif not identity:
            return
        atomic_json(_receipt(table, period), dict(cutoff=batch.cutoff, table=table, period=period, identity=identity))
        if table in ('income', 'balance', 'cashflow', 'indicator'):
            # Only the current table can be used by its immediate event pass and rotating audit.
            if batch.recent and next(iter(batch.recent))[0] != table:
                batch.recent.clear()
            batch.recent[table, period] = (identity, rows)
            if len(batch.recent) > 4:
                batch.recent.pop(next(iter(batch.recent)))
    except OSError as exc:
        Logger.warning(f'Financial receipt not retained for {table}/{period}: {type(exc).__name__}. Refresh next run.')


def current_snapshot(table: str, period: int) -> pd.DataFrame | None:
    batch = _CURRENT.get()
    item = batch.recent.get((table, period)) if batch is not None else None
    if item is not None and item[0] == _identity(DB.DBPath('financial', table).path_exact(period)):
        return item[1]
    return None
