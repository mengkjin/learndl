"""Backfill missing convertible, futures and ETF one-minute trading sessions."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import TypedDict

import numpy as np
import pandas as pd

from src.automation.nightly_maintenance import log_date_plan
from src.proj import CALENDAR, DB, Dates, Logger, MACHINE, PATH
from src.shared.file_ops import atomic_json

from . import bar_min
from .initializer import MinDataType, QuotaExceeded
from .sec_none_migration import EveningEnded, Migration
from .storage import SpaceDeferred, check_space, date_lock, disk_full, frame_bytes

__all__ = ['ALT_QUOTA_REACHED', 'backfill_alt_minutes']

ALT_QUOTA_REACHED = 'backfill quota reached'
_FLOOR = 20100101
_ASSETS = (MinDataType.CB, MinDataType.FUT, MinDataType.ETF)
_BAR_COLUMNS = {'code', 'datetime', 'open', 'high', 'low', 'close', 'volume', 'amount'}


class _WrongSession(ValueError):
    """A minute cache or provider response belongs to a different partition."""


class _Cutoff(TypedDict):
    date: int
    reason: str


def _load_cutoffs(path: Path) -> dict[str, _Cutoff]:
    try:
        cutoffs = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(cutoffs, dict) or any(
        asset not in _ASSETS or not isinstance(record, dict)
        or type(record.get('date')) is not int or record['date'] < _FLOOR
        or not isinstance(record.get('reason'), str)
        for asset, record in cutoffs.items()
    ):
        raise ValueError(f'Invalid RCQuant alternative minute cutoffs at {path}')
    return cutoffs


def _has_valid_prices(frame: pd.DataFrame, codes: pd.Series, date: int, asset: MinDataType) -> bool:
    if not _BAR_COLUMNS.issubset(frame):
        raise ValueError(f'{date} {asset}: invalid RCQuant minute columns')
    timestamps = pd.to_datetime(frame['datetime'], errors='coerce')
    if timestamps.isna().any() or not frame['code'].isin(codes).all():
        raise ValueError(f'{date} {asset}: invalid minute timestamps or unexpected instrument codes')
    if timestamps.dt.tz is not None:
        timestamps = timestamps.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    target = pd.Timestamp(str(date))
    days = timestamps.dt.normalize()
    valid = days.eq(target)
    if asset == MinDataType.FUT:
        session = frame.get('trading_date')
        if session is not None and not pd.to_datetime(
            session.astype(str), format='mixed', errors='coerce',
        ).dt.strftime('%Y%m%d').eq(str(date)).all():
            raise _WrongSession(f'{date} {asset}: minute response contains another trading session')
        # Friday evening and its Saturday tail belong to Monday. A holiday
        # between trading weekdays breaks the night session before reopening.
        previous = pd.Timestamp(str(int(CALENDAR.td(date, -1))))
        elapsed = timestamps - days
        valid &= elapsed.between(pd.Timedelta(hours=8), pd.Timedelta(hours=16))
        if previous + pd.offsets.BDay() == target:
            valid |= days.eq(previous) & elapsed.ge(pd.Timedelta(hours=20, minutes=55))
            valid |= days.eq(previous + pd.Timedelta(days=1)) & elapsed.le(pd.Timedelta(hours=2, minutes=30))
    if not valid.all():
        raise _WrongSession(f'{date} {asset}: minute response contains another trading session')
    close = pd.to_numeric(frame['close'], errors='coerce')
    return bool((np.isfinite(close) & close.gt(0)).any())


def _backfill_day(
    date: int, asset: MinDataType, guard: Callable[[], None], reserve_bytes: int,
) -> tuple[bool, str | None]:
    """Return whether a file was published, or the reason for a confirmed empty day."""
    root = bar_min.RQ_PATH
    key = bar_min.src_key(asset)
    target = DB.path('trade', key, date, use_alt=False)
    with date_lock(root, asset, date):
        if target.is_file():
            return False, None
        guard()
        check_space(root / f'{asset}list', 0, reserve_bytes, operation=f'{date} {asset} instrument list')
        check_space(target, 0, reserve_bytes, operation=f'{date} {asset} minute output')
        instruments = bar_min.rcquant_instrument_list(date, asset, raise_on_quota=True, strict=True)
        if len(instruments.index) == 0:
            return False, 'no listed instruments'
        # The date-filtered list contains historical contracts whose current status is delisted.
        if 'code' not in instruments or not instruments['code'].map(
            lambda code: isinstance(code, str) and bool(code.strip())
        ).all():
            raise ValueError(f'{date} {asset}: invalid RCQuant instrument codes')
        codes = instruments['code'].drop_duplicates()
        guard()
        frame = bar_min.load_min(date, asset)
        try:
            reusable = frame is not None and not frame.empty and _has_valid_prices(frame, codes, date, asset)
        except _WrongSession:
            reusable = False
        if frame is None or not reusable:
            bar_min._require_rq_init()
            guard()
            response = bar_min.rq_get_price(codes.to_numpy(str), date, raise_on_quota=True)
            if response is None or (isinstance(response, pd.DataFrame) and len(response.index) == 0):
                return False, 'no minute rows'
            if not isinstance(response, pd.DataFrame):
                raise ValueError(f'{date} {asset}: invalid RCQuant minute response')
            frame = bar_min.provider_min_frame(response, asset)
            if not _has_valid_prices(frame, codes, date, asset):
                return False, 'no finite positive minute closes'
            guard()
            raw_path = bar_min.raw_min_path(date, asset)
            check_space(raw_path, frame_bytes(frame), reserve_bytes, operation=f'{date} {asset} raw minutes')
            bar_min.write_min(frame, date, asset)
        guard()
        check_space(target, frame_bytes(frame), reserve_bytes, operation=f'{date} {asset} minute output')
        bar_min._save_bar(frame, 'trade', key, date)
        return True, None


def backfill_alt_minutes(
    guard: Callable[[], None], reserve_bytes: int, *, quota_day: str | None = None, revision: str | None = None,
) -> tuple[str, str]:
    """Run under the shared RCQuant execution lock and return a maintenance status."""
    now = CALENDAR.now(bj_tz=True)
    if now.hour < 21:
        return 'skipped', f'{now:%H:%M} Asia/Shanghai is before 21:00'
    if not MACHINE.updatable:
        return 'skipped', f'{MACHINE.name} does not update RCQuant minute data'

    if quota_day is None:
        return _fill_gaps(guard, reserve_bytes)
    state = bar_min.RQ_PATH / '.sec_none_migration'
    state.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state / 'progress.sqlite')) as db:
        job = Migration(bar_min.RQ_PATH, PATH.miscel / 'exfactor', db, started_at=None)
        if job.read('quota_exhausted', quota_day):
            return ALT_QUOTA_REACHED, f'RCQuant quota exceeded earlier on {quota_day} (Asia/Shanghai); this attempt published 0'
        status, details = _fill_gaps(guard, reserve_bytes, job=job if revision is not None else None, revision=revision)
        if status == ALT_QUOTA_REACHED:
            job.mark('quota_exhausted', quota_day)
        return status, details


def _fill_gaps(guard: Callable[[], None], reserve_bytes: int, *, job=None, revision: str | None = None) -> tuple[str, str]:
    path = bar_min.RQ_PATH / '.alt_minute_backfill' / 'cutoffs.json'
    cutoffs = _load_cutoffs(path)
    stage = f'alt_minute_{revision}'
    frozen = job.read(stage, 'plan') if job is not None else None
    if frozen is None:
        upper = {asset: CALENDAR.cd(bar_min.src_start_date(asset), -1) for asset in _ASSETS}
        stored = {asset: set(bar_min.stored_dates(asset)) for asset in _ASSETS}
        frozen = [(date, asset) for date in reversed(Dates(_FLOOR, max(upper.values()))) for asset in _ASSETS
                  if date <= upper[asset] and date not in stored[asset]
                  and (asset not in cutoffs or date > cutoffs[asset]['date'])]
        if job is not None:
            job.mark(stage, 'plan', frozen)
    plan = [(date, asset) for date, asset in ((date, MinDataType(asset)) for date, asset in frozen) if
            (asset not in cutoffs or date > cutoffs[asset]['date'])
            and (job is None or not job.read(stage, f'{asset}/{date}'))]
    dates_by_asset: dict[str, list[int]] = {asset: [] for asset in _ASSETS}
    for date, asset in plan:
        dates_by_asset[asset].append(date)
    log_date_plan('Nightly alternative minute backfill plan (newest first)', dates_by_asset)

    filled: dict[MinDataType, int] = dict.fromkeys(_ASSETS, 0)
    resolved = set()
    last = 'none'
    unresolved = 0
    status, reason = 'complete', 'all eligible gaps checked'
    try:
        for date, asset in plan:
            cutoff = cutoffs.get(asset)
            if cutoff and date <= cutoff['date']:
                continue
            last = f'{date} {asset}'
            if job is not None:
                guard()
                if DB.path('trade', bar_min.src_key(asset), date, use_alt=False).is_file():
                    job.mark(stage, f'{asset}/{date}')
                    resolved.add((date, asset))
                    continue
            published, empty_reason = _backfill_day(date, asset, guard, reserve_bytes)
            if job is not None:
                if published:
                    job.mark(stage, f'{asset}/{date}')
                    resolved.add((date, asset))
                elif empty_reason is None:
                    unresolved += 1
            if published:
                filled[asset] += 1
                Logger.info(f'RCQuant alternative minute backfill published {last}')
            if empty_reason is not None:
                check_space(path, 0, reserve_bytes, operation=f'{last} history cutoff')
                record: _Cutoff = {'date': date, 'reason': empty_reason}
                atomic_json(path, cutoffs | {asset: record})
                cutoffs[asset] = record
                Logger.warning(f'RCQuant alternative minute backfill stopped {asset} at {date}, {empty_reason}')
    except QuotaExceeded:
        status, reason = ALT_QUOTA_REACHED, 'RCQuant daily quota exhausted'
    except EveningEnded:
        status, reason = 'deadline deferred', 'maintenance cutoff reached'
    except SpaceDeferred as exc:
        status, reason = 'space deferred', str(exc)
    except Exception as exc:
        if not disk_full(exc):
            raise RuntimeError(f'RCQuant alternative minute backfill failed at {last}: {exc}') from exc
        status, reason = 'space deferred', str(exc)
    if job is not None and status == 'complete' and unresolved:
        status, reason = 'waiting on data', f'{unresolved} gaps remain pending'
    if job is not None and status == 'complete' and not any(filled.values()):
        reason = 'no work, all historical gaps resolved'
    counts = ', '.join(f'{asset}={filled[asset]}' for asset in _ASSETS)
    stops = ', '.join(f'{asset}={record["date"]} ({record["reason"]})' for asset, record in cutoffs.items())
    detail = f'{reason}; published {counts}; last {last}; history cutoffs {stops or "none"}'
    if job is not None:
        remaining = sum(1 for date, asset in plan if
                        (asset not in cutoffs or date > cutoffs[asset]['date'])
                        and (date, asset) not in resolved)
        detail += f'; remaining {remaining} asset dates'
    return status, detail
