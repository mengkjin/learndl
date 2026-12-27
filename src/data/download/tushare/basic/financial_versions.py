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
from src.proj.db.io.vendor_versions import LEGACY_ROW, observed_rows
from src.shared.file_ops import atomic_json

from .fetcher import TushareIterateFetcher
from .financial import APIS, INDICATOR_FIELDS, fetch_period, publish_period
from .financial_history import audit_period, preserve_change, row_hashes, snapshot_identity

__all__ = ['STATEMENTS', 'fetch_snapshot', 'refresh_disclosures']

STATEMENTS = ('income', 'cashflow', 'balance')
_Request = Callable[..., pd.DataFrame]


def _combine(current: pd.DataFrame, original: pd.DataFrame, label: str, *, keep_originals: bool) -> pd.DataFrame:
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
    Logger.info(f'{label}: {int(earlier.sum())}/{len(original)} earlier consolidated filings')
    if keep_originals:
        return TushareIterateFetcher._concat_pages(
            [current.assign(**{LEGACY_ROW: True}), original[current.columns].assign(**{LEGACY_ROW: earlier})])
    extra = original.loc[earlier, current.columns]
    if extra.empty:
        return current
    return TushareIterateFetcher._concat_pages([current, extra])


def fetch_snapshot(table: str, period: int, request: _Request, *,
                   checkpoint: Callable[[], None] | None = None,
                   expected: os.stat_result | None = None, keep_originals: bool = False) -> pd.DataFrame:
    """Fetch both complete slices before a single atomic publication."""
    current = fetch_period(table, period, request, checkpoint=checkpoint, expected=expected)
    if table not in STATEMENTS or current.empty:
        return current
    original = fetch_period(table, period, request, checkpoint=checkpoint, expected=expected, original=True)
    if original.empty:
        # Empty API frames do not pass through code_to_secid.
        original = original.assign(secid=pd.Series(dtype='int64'))
    return _combine(current, original, f'{table}/{period}', keep_originals=keep_originals)


def _events(table: str, day: int, request: _Request) -> pd.DataFrame:
    disclosure = 'ann_date' if table == 'indicator' else 'f_ann_date'

    def validate(page: pd.DataFrame):
        required = {'ts_code', 'end_date', 'ann_date', 'update_flag'}
        if table in STATEMENTS:
            required.update(('f_ann_date', 'report_type'))
        else:
            required.update(INDICATOR_FIELDS)
        if (not required.issubset(page) or page.ts_code.isna().any()
                or not page[disclosure].astype(str).eq(str(day)).all()
                or (table in STATEMENTS and not page.report_type.astype(str).eq('1').all())
                or not page.end_date.astype(str).str.fullmatch(r'[0-9]{4}(0331|0630|0930|1231)').all()
                or page.end_date.astype(str).gt(str(day)).any()):
            raise ValueError(f'{table}/{day}: invalid actual disclosure response')

    def query(**filters):
        return TushareIterateFetcher(
            f'financial_disclosures_{table}', request, request_name=APIS[table], already_locked=True,
            breakpoint=False, validate_page=validate, max_offset=100000, **filters).fetch()

    return query(**{disclosure: str(day)})


def _matches(table: str, frame: pd.DataFrame, events: pd.DataFrame) -> bool:
    """Check full rows, including same-day corrections and candidate multiplicity."""
    if not set(events.columns).issubset(frame):
        return False
    if table == 'indicator':
        if set(frame).difference({'secid'}) != set(events):
            return False
        mask = frame.ann_date.astype(str).isin(events.ann_date.astype(str))
    else:
        mask = (frame.report_type.astype(str).eq('1') &
                frame.f_ann_date.astype(str).isin(events.f_ann_date.astype(str)))
    actual = frame.loc[mask, events.columns]
    return len(actual) == len(events) and sorted(row_hashes(actual)) == sorted(row_hashes(events))


def _capture_indicator(period: int, events: pd.DataFrame, request: _Request, cutoff: int) -> bool:
    """Archive verified historical differences without invalidating in-flight replay receipts."""
    path = DB.DBPath('financial', 'indicator').path_exact(period)
    with output_lock(path):
        before = snapshot_identity(path)
        stored = observed_rows(Load.df(path, key_column=None)) if before else pd.DataFrame()
        if _matches('indicator', stored, events):
            return False
    frame = fetch_snapshot('indicator', period, request)
    if not _matches('indicator', frame, events):
        raise ValueError(f'indicator/{period}: report period inconsistent with announcement feed')
    # A complete snapshot can also remove an earlier version or silently
    # change other issuers. Only the regular period writer publishes live data.
    with output_lock(path):
        if snapshot_identity(path) != before:
            raise RuntimeError(f'indicator/{period}: changed during announcement refresh')
        days = tuple(sorted(set(map(int, events.ann_date))))
        receipt = preserve_change('indicator', period, stored, frame, source='pending',
                                  cutoff=cutoff, event_days=days)
        if not receipt:
            raise RuntimeError(f'indicator/{period}: missing historical version evidence')
    Logger.warning(f'Financial indicator history pending review {period}: {receipt}')
    return True


def _refresh(table: str, period: int, events: pd.DataFrame, request: _Request) -> bool:
    path = DB.DBPath('financial', table).path_exact(period)
    before = path.stat() if path.exists() else None
    matching = False
    stored = pd.DataFrame()
    if before is not None:
        stored = observed_rows(Load.df(path, key_column=None))
        matching = _matches(table, stored, events)
        if matching:
            # A type 5 row can arrive later than its corresponding type 1 restatement.
            revised = events.loc[events.ann_date.astype(str).lt(events.f_ann_date.astype(str))]
            originals = stored.loc[stored.report_type.astype(str).eq('5')]
            earliest = pd.to_numeric(originals.f_ann_date, errors='coerce').groupby(originals.ts_code).min()
            if revised.ts_code.map(earliest).lt(pd.to_numeric(revised.f_ann_date)).all():
                return False
    frame = fetch_snapshot(table, period, request, keep_originals=True)
    if not _matches(table, frame, events):
        raise ValueError(f'{table}/{period}: report period inconsistent with actual disclosure feed')
    fresh = frame.drop(columns=LEGACY_ROW, errors='ignore')
    if matching and set(fresh) == set(stored).difference({LEGACY_ROW}):
        if sorted(row_hashes(fresh)) == sorted(row_hashes(stored[fresh.columns])):
            return False
    if not publish_period(table, period, frame, expected=before, expect_absent=before is None):
        raise RuntimeError(f'{table}/{period}: concurrent disclosure refresh, retry required')
    return True


def refresh_disclosures(table: str, cutoff: int, request: _Request, *, cursor: Path | None = None,
                        audit: bool = False) -> int:
    """Overlap three calendar days, including weekends. Replay missed days after an interruption."""
    if table not in (*STATEMENTS, 'indicator'):
        raise ValueError(f'Unsupported financial disclosure table: {table}')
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
                # Concatenation would silently turn an absent column into a blank.
                if any(set(page) != set(groups[0]) for page in groups[1:]):
                    raise ValueError(f'{table}/{start}-{stop}: inconsistent disclosure columns')
                for period, events in pd.concat(groups, ignore_index=True).groupby('end_date'):
                    if table == 'indicator':
                        changed += int(_capture_indicator(int(str(period)), events, request, cutoff))
                    else:
                        changed += int(_refresh(table, int(str(period)), events, request))
            atomic_json(cursor, {'through': int(stop.strftime('%Y%m%d'))})
            start = stop + timedelta(days=1)
    action = 'staged for review' if table == 'indicator' else 'refreshed'
    Logger.info(f'financial/{table}: actual disclosures through {cutoff}, {action} {changed} periods')
    if audit:
        try:
            audit_period(table, cutoff, lambda period: fetch_snapshot(table, period, request, keep_originals=True)
                         .drop(columns=LEGACY_ROW, errors='ignore'))
        except Exception as exc:
            Logger.warning(f'Financial history audit failed {table}/{cutoff}: {type(exc).__name__}: {exc}')
    return changed
