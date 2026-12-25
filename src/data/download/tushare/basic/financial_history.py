"""Keep source evidence outside PIT inputs and rotate historical vendor comparisons."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from time import time_ns

import pandas as pd

from src.proj import CALENDAR, DB, Logger, MACHINE, PATH
from src.proj.db import Load, Save
from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import atomic_json

__all__ = ['audit_period', 'preserve_change', 'row_hashes', 'snapshot_identity']


def _root() -> Path:
    return PATH.local / MACHINE.name / 'financial_disclosures'


def snapshot_identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        state = path.stat()
    except FileNotFoundError:
        return None
    return state.st_dev, state.st_ino, state.st_mtime_ns, state.st_size


def row_hashes(data: pd.DataFrame) -> pd.Series:
    """Normalize page-dependent numeric dtypes without dropping duplicate rows or nulls."""
    identifiers = {'ts_code', 'end_date', 'ann_date', 'f_ann_date', 'comp_type', 'report_type',
                   'end_type', 'update_flag'}
    normalized = pd.DataFrame({key: data[key].astype('string') if key in identifiers else
                               pd.to_numeric(data[key]).astype('float64') for key in sorted(map(str, data.columns))})
    return pd.util.hash_pandas_object(normalized, index=False)


def _delta(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if set(left) != set(right) or left.empty or right.empty:
        return left, right

    def identity(frame: pd.DataFrame):
        hashes = row_hashes(frame)
        return pd.MultiIndex.from_arrays([hashes, hashes.groupby(hashes).cumcount()])

    prior, current = identity(left), identity(right)
    return left.loc[~prior.isin(current)], right.loc[~current.isin(prior)]


def preserve_change(table: str, period: int, stored: pd.DataFrame, fetched: pd.DataFrame, *,
                    source: str, cutoff: int, event_days: tuple[int, ...] = ()) -> Path | None:
    """Capture removed and added vendor rows. These files are never loader inputs."""
    removed, added = _delta(stored, fetched)
    if removed.empty and added.empty:
        return None
    digest = sha256()
    for rows in (removed, added):
        digest.update(repr((sorted(map(str, rows.columns)), len(rows))).encode())
        if not rows.empty:
            digest.update(row_hashes(rows).sort_values().to_numpy().tobytes())
    folder = _root() / source / table / str(period) / digest.hexdigest()
    receipt = folder / f'{cutoff}-{time_ns()}.json'
    for label, rows in (('before', removed), ('after', added)):
        path = folder / f'{label}.feather'
        if not rows.empty and not path.exists() and not Save.df(rows.reset_index(drop=True), path):
            raise OSError(f'{table}/{period}: cannot archive {label} rows')
    atomic_json(receipt, dict(table=table, period=period, observed=cutoff, source=source, event_days=event_days,
                              stored=len(stored), fetched=len(fetched), removed=len(removed), added=len(added),
                              stored_columns=sorted(map(str, stored)), fetched_columns=sorted(map(str, fetched))))
    return receipt


def audit_period(table: str, cutoff: int, fetch: Callable[[int], pd.DataFrame]) -> None:
    """Check one mature quarter per table per cutoff. Never publish silent changes."""
    cursor = _root() / 'audit' / f'{table}.json'
    with output_lock(cursor):
        state = PATH.read_json(cursor) if cursor.exists() else {}
        if state.get('attempted', 0) >= cutoff:
            return
        mature = int(CALENDAR.cd(cutoff, -120))
        periods = {int(p) for p in DB.dates('financial', table)
                   if 19970331 <= p <= mature and p % 10000 in (331, 630, 930, 1231)}
        periods.update(map(int, CALENDAR.qe_within(20050630, mature)))
        if not periods:
            return
        records = state.setdefault('periods', {})
        period = min(periods, key=lambda p: (records.get(str(p), {}).get('attempted', 0), -p))
        state['attempted'] = cutoff
        record = records.setdefault(str(period), {})
        record['attempted'] = cutoff
        try:
            path = DB.DBPath('financial', table).path_exact(period)
            before = snapshot_identity(path)
            fresh = fetch(period)
            if fresh.empty:
                raise ValueError(f'{table}/{period}: empty historical response')
            with output_lock(path):
                if snapshot_identity(path) != before:
                    raise RuntimeError(f'{table}/{period}: changed during historical comparison')
                old = Load.df(path, key_column=None) if before else pd.DataFrame()
                receipt = preserve_change(table, period, old, fresh, source='audit', cutoff=cutoff)
            record.pop('failure', None)
            record.update(checked=cutoff, status='different' if receipt else 'matched',
                          receipt=str(receipt) if receipt else None)
            if receipt:
                Logger.warning(f'Financial history difference {table}/{period}, review required: {receipt}')
            else:
                Logger.info(f'Financial history verified {table}/{period}: {len(fresh)} rows')
        except Exception as exc:
            record.update(status='failed', failure=type(exc).__name__)
            raise
        finally:
            atomic_json(cursor, state)
