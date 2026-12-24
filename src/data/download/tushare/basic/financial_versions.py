"""Fetch consolidated statements and discover restatements by actual publication day."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
import os
from pathlib import Path

import pandas as pd

from src.proj import DB, Logger, MACHINE, PATH
from src.proj.db import Load
from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import atomic_json

from .fetcher import TushareIterateFetcher
from .financial import APIS, fetch_period, publish_period

__all__ = ['STATEMENTS', 'fetch_snapshot', 'refresh_disclosures']

STATEMENTS = ('income', 'cashflow', 'balance')
_Request = Callable[..., pd.DataFrame]


def _combine(current: pd.DataFrame, original: pd.DataFrame, label: str) -> pd.DataFrame:
    """Only fill the earlier interval. A type 5 row cannot supersede a type 1 disclosure."""
    if not current.report_type.astype(str).eq('1').all():
        raise ValueError(f'{label}: unexpected default report type')
    if set(original.columns) != set(current.columns):
        raise ValueError(f'{label}: original report schema mismatch')
    if original.empty:
        return current
    dates = pd.to_datetime(original.f_ann_date, format='%Y%m%d', errors='coerce')
    if (dates.isna().any() or not original.f_ann_date.astype(str).str.fullmatch('[0-9]{8}').all()
            or original.f_ann_date.astype(str).lt(original.end_date.astype(str)).any()):
        raise ValueError(f'{label}: invalid original disclosure date')
    first = pd.to_numeric(current.f_ann_date, errors='coerce').groupby(current.ts_code).min()
    original_day = pd.to_numeric(original.f_ann_date)
    earlier = original_day.lt(original.ts_code.map(first))
    # Keep all ties within this version for the PIT conflict checks.
    extra = original.loc[earlier, current.columns]
    Logger.info(f'{label}: {len(extra)}/{len(original)} earlier consolidated filings, '
                f'{extra.ts_code.nunique()} tickers')
    if extra.empty:
        return current
    return TushareIterateFetcher._concat_pages([current, extra])


def fetch_snapshot(table: str, period: int, request: _Request, *,
                   checkpoint: Callable[[], None] | None = None,
                   expected: os.stat_result | None = None) -> pd.DataFrame:
    """Fetch both complete slices before a single atomic publication."""
    current = fetch_period(table, period, request, checkpoint=checkpoint, expected=expected)
    if table not in STATEMENTS or current.empty:
        return current
    original = fetch_period(table, period, request, checkpoint=checkpoint, expected=expected, original=True)
    if original.empty:
        # Empty API frames do not pass through code_to_secid.
        original = original.assign(secid=pd.Series(dtype='int64'))
    return _combine(current, original, f'{table}/{period}')


def _events(table: str, day: int, request: _Request) -> pd.DataFrame:
    def validate(page: pd.DataFrame):
        required = {'ts_code', 'end_date', 'f_ann_date', 'report_type', 'ann_date', 'update_flag'}
        if (not required.issubset(page) or page.ts_code.isna().any()
                or not page.f_ann_date.astype(str).eq(str(day)).all()
                or not page.report_type.astype(str).eq('1').all()
                or not page.end_date.astype(str).str.fullmatch(r'[0-9]{4}(0331|0630|0930|1231)').all()
                or page.end_date.astype(str).gt(str(day)).any()):
            raise ValueError(f'{table}/{day}: invalid actual disclosure response')

    return TushareIterateFetcher(
        f'financial_disclosures_{table}', request, request_name=APIS[table], already_locked=True,
        breakpoint=False, validate_page=validate, max_offset=100000, f_ann_date=str(day)).fetch()


def _row_hashes(data: pd.DataFrame) -> list[int]:
    # API pages infer numeric fields separately, including all-null columns.
    identifiers = {'ts_code', 'end_date', 'ann_date', 'f_ann_date', 'comp_type', 'report_type',
                   'end_type', 'update_flag'}
    normalized = pd.DataFrame({key: data[key].astype('string') if key in identifiers else
                               pd.to_numeric(data[key]).astype('float64') for key in data})
    return sorted(pd.util.hash_pandas_object(normalized, index=False).tolist())


def _matches(frame: pd.DataFrame, events: pd.DataFrame) -> bool:
    """Check full rows, including same-day corrections and candidate multiplicity."""
    if not set(events.columns).issubset(frame):
        return False
    actual = frame.loc[frame.report_type.astype(str).eq('1') &
                       frame.f_ann_date.astype(str).isin(events.f_ann_date.astype(str)), events.columns]
    if len(actual) != len(events):
        return False

    return _row_hashes(actual) == _row_hashes(events)


def _refresh(table: str, period: int, events: pd.DataFrame, request: _Request) -> bool:
    path = DB.DBPath('financial', table).path_exact(period)
    before = path.stat() if path.exists() else None
    matching = False
    stored = pd.DataFrame()
    if before is not None:
        stored = Load.df(path, key_column=None)
        matching = _matches(stored, events)
        if matching:
            # A type 5 row can arrive later than its corresponding type 1 restatement.
            revised = events.loc[events.ann_date.astype(str).lt(events.f_ann_date.astype(str))]
            originals = stored.loc[stored.report_type.astype(str).eq('5')]
            earliest = pd.to_numeric(originals.f_ann_date, errors='coerce').groupby(originals.ts_code).min()
            if revised.ts_code.map(earliest).lt(pd.to_numeric(revised.f_ann_date)).all():
                return False
    frame = fetch_snapshot(table, period, request)
    if not _matches(frame, events):
        raise ValueError(f'{table}/{period}: report period inconsistent with actual disclosure feed')
    if matching and set(frame.columns).issubset(stored) and _row_hashes(frame) == _row_hashes(stored[frame.columns]):
        return False
    if not publish_period(table, period, frame, expected=before, expect_absent=before is None):
        raise RuntimeError(f'{table}/{period}: concurrent disclosure refresh, retry required')
    return True


def refresh_disclosures(table: str, cutoff: int, request: _Request, *, cursor: Path | None = None) -> int:
    """Overlap three calendar days, including weekends. Replay missed days after an interruption."""
    cursor = cursor or PATH.local / MACHINE.name / 'financial_disclosures' / f'{table}.json'
    end = datetime.strptime(str(cutoff), '%Y%m%d').date()
    changed = 0
    with output_lock(cursor):
        start = end - timedelta(days=2)
        if cursor.exists():
            state = PATH.read_json(cursor)
            previous = datetime.strptime(str(state.get('through') or state['start']), '%Y%m%d').date()
            if previous > end:
                return 0
            start = min(start, previous - timedelta(days=1) if 'through' in state else previous)
        else:
            atomic_json(cursor, {'start': int(start.strftime('%Y%m%d'))})
        while start <= end:
            stop = min(end, start + timedelta(days=6))
            pages = [_events(table, int((start + timedelta(days=i)).strftime('%Y%m%d')), request)
                     for i in range((stop - start).days + 1)]
            groups = [p for p in pages if not p.empty]
            if groups:
                for period, events in pd.concat(groups, ignore_index=True).groupby('end_date'):
                    changed += int(_refresh(table, int(str(period)), events, request))
            atomic_json(cursor, {'through': int(stop.strftime('%Y%m%d'))})
            start = stop + timedelta(days=1)
    Logger.info(f'financial/{table}: actual disclosures through {cutoff}, refreshed {changed} periods')
    return changed
