"""Run resumable maintenance handlers under one stable schedule."""
from __future__ import annotations

__all__ = [
    'HANDLERS',
    'disk_reserve_gib',
    'run_formula_repair',
    'log_date_plan',
    'minute_downstream',
    'run_alt_minute_backfill',
    'run',
]

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from datetime import datetime
import os
import sqlite3
import time
from zoneinfo import ZoneInfo

import portalocker
import yaml

from src.automation.scheduling.nightly_window import load_window, manual_nightly_slot
from src.proj import Logger, MACHINE, PATH

def _disk_reserve_gib() -> int:
    reserve = yaml.safe_load((PATH.main / 'configs/automation/nightly.yaml').read_text()).get('disk_reserve_gib', 50)
    if type(reserve) is not int or reserve < 0:
        raise ValueError('nightly disk_reserve_gib must be a nonnegative integer')
    return reserve


disk_reserve_gib = _disk_reserve_gib


def log_date_plan(label: str, dates_by_name: Mapping[str, Sequence[int]], *, unit: str = 'trading days') -> None:
    """Log targets together when their date ranges and counts match."""
    ranges: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    complete = []
    for name, days in sorted(dates_by_name.items()):
        if len(days):
            ranges[min(days), max(days), len(days)].append(name)
        else:
            complete.append(name)
    for (first, last, count), names in sorted(ranges.items()):
        Logger.info(f'{label} | {first}–{last}, {count} {unit} | {", ".join(names)}', vb_level=0)
    if complete:
        Logger.info(f'{label} | no pending dates | {", ".join(complete)}', vb_level=0)
    elif not ranges:
        Logger.info(f'{label} | no targets', vb_level=0)


def minute_downstream(guard: Callable[[], None], _slot: float) -> tuple[str, str]:
    from src.automation.maintenance_stages import StageReports
    from src.data.download.other_source.rcquant import bar_min
    from src.data.download.other_source.rcquant.sec_minute_downstream import (
        RESUME_REVISION, rebuild_minute_consumers,
    )
    from src.data.download.other_source.rcquant.sec_none_migration import Migration
    from src.data.download.other_source.rcquant.storage import GIB, SpaceDeferred

    root = bar_min.RQ_PATH
    state = root / '.sec_none_migration'
    ledger = state / 'progress.sqlite'
    missing = f'missing bounds for {RESUME_REVISION} in {ledger}'
    if not ledger.is_file():
        return 'waiting on data', missing

    with (portalocker.Lock(state / 'migration.lock', timeout=0),
          closing(sqlite3.connect(f'{ledger.as_uri()}?mode=rw', uri=True)) as db):
        job = Migration(root, PATH.miscel / 'exfactor', db, started_at=None)
        job.guard = guard
        job.reserve_bytes = _disk_reserve_gib() * GIB
        bounds = job.read(RESUME_REVISION, 'bounds')
        if bounds is None:
            return 'waiting on data', missing
        if job.read(RESUME_REVISION, 'complete_v2') and not isinstance(getattr(guard, 'stage_reports', None), StageReports):
            return 'complete', f'{RESUME_REVISION} previously published, skipping'
        try:
            if not rebuild_minute_consumers(job, bounds):
                return 'waiting on data', f'{RESUME_REVISION} DataBlock publication pending'
        except SpaceDeferred as exc:
            return 'space deferred', str(exc)
        return 'complete', f'{RESUME_REVISION} published'


def run_formula_repair(guard, slot: float) -> tuple[str, str]:
    from src.automation.nightly_factor_repair import factor_formula_repair

    return factor_formula_repair(guard, slot, _disk_reserve_gib())


def _rcquant_alt_minutes(guard: Callable[[], None], slot: float, *, revision: str | None = None) -> tuple[str, str]:
    from src.data.download.other_source.rcquant.alt_minute_backfill import backfill_alt_minutes
    from src.data.download.other_source.rcquant.storage import GIB

    night = datetime.fromtimestamp(slot, ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    if revision is None:
        return backfill_alt_minutes(guard, _disk_reserve_gib() * GIB, quota_day=night)
    return backfill_alt_minutes(guard, _disk_reserve_gib() * GIB, quota_day=night, revision=revision)


HANDLERS = {
    'rcquant_alt_minutes': _rcquant_alt_minutes,
    'minute_downstream': minute_downstream,
    'factor_formula_repair': run_formula_repair,
}


def _check_deadline(cutoff: float) -> None:
    if time.time() >= cutoff:
        from src.data.download.other_source.rcquant.sec_none_migration import EveningEnded

        raise EveningEnded


def _report_status(name: str, status: str, details: str) -> None:
    from src.data.download.other_source.rcquant.alt_minute_backfill import ALT_QUOTA_REACHED

    summary = f'Nightly {name} {status}, {details}'
    if status in (ALT_QUOTA_REACHED, 'quota deferred', 'deadline deferred', 'space deferred',
                  'waiting on data'):
        Logger.conclude(summary, level='warning')
        Logger.warning(summary, vb_level=0)
    else:
        Logger.conclude(summary, level='info')
        Logger.info(summary, vb_level=0)


def run_alt_minute_backfill() -> None:
    """Run only the first nightly stage from the standalone script."""
    now = time.time()
    cutoff = load_window(PATH.main, now, manual=True).cutoff
    status, details = _rcquant_alt_minutes(lambda: _check_deadline(cutoff), now)
    _report_status('rcquant_alt_minutes', status, details)


def run():
    from src.data.download.other_source.rcquant.sec_none_migration import EveningEnded
    from src.data.download.other_source.rcquant.storage import disk_full

    if MACHINE.name != 'mengkjin-server':
        raise RuntimeError('Nightly maintenance is configured for mengkjin-server')
    slot_text = os.environ.get('LEARNDL_NIGHTLY_SLOT')
    if slot_text is None:
        now = time.time()
        slot = manual_nightly_slot(PATH.main, now)
        window = load_window(PATH.main, now, manual=True)
    else:
        slot = float(slot_text)
        window = load_window(PATH.main, slot)
    cutoff = float(os.environ.get('LEARNDL_NIGHTLY_CUTOFF', window.cutoff))
    cutoff_message = f'Nightly maintenance checkpoint cutoff {datetime.fromtimestamp(cutoff, ZoneInfo("Asia/Shanghai"))}'
    if set(window.tasks) - HANDLERS.keys() or len(set(window.tasks)) != len(window.tasks):
        raise ValueError('Unknown or duplicate nightly maintenance tasks')

    def guard():
        _check_deadline(cutoff)

    from src.automation.scheduling.data_maintenance import configured
    if configured():
        from src.automation.maintenance_logs import capture_night
        from src.automation.maintenance_work import nightly_jobs, run_work
        from src.automation.maintenance_nights import begin
        from src.automation.scheduling.config import runtime_dir

        jobs = nightly_jobs(window.tasks)

        manual = slot_text is None or os.environ.get('LEARNDL_NIGHTLY_MANUAL') == '1'
        run_id = os.environ.get('LEARNDL_MANAGED_RUN', 'manual')
        reporting = begin(slot, window.hard_deadline, jobs, run_id, manual=manual)

        def execute(job):
            try:
                if job.identity == 'rcquant_alt_minutes':
                    return _rcquant_alt_minutes(guard, slot, revision=job.revision)
                return HANDLERS[job.identity](guard, slot)
            except EveningEnded:
                return 'deadline deferred', 'maintenance checkpoint cutoff reached'

        def attempt(job):
            try:
                guard()
            except EveningEnded:
                return 'deadline deferred', 'maintenance checkpoint cutoff reached; no download started'
            return execute(job)

        if reporting:
            with capture_night(runtime_dir() / 'data-maintenance' / 'segments', run_id, manual=manual) as capture:
                Logger.info(cutoff_message, vb_level=0)
                run_work('nightly_maintenance', jobs, attempt, lambda: None, night=slot, night_capture=capture)
        else:
            Logger.info(cutoff_message, vb_level=0)
            run_work('nightly_maintenance', jobs, attempt, lambda: None)
        return

    Logger.info(cutoff_message, vb_level=0)
    for name in window.tasks:
        try:
            guard()
            status, details = HANDLERS[name](guard, slot)
        except EveningEnded:
            status, details = 'deadline deferred', 'maintenance checkpoint cutoff reached'
        except Exception as exc:
            if not disk_full(exc):
                Logger.conclude(f'Nightly {name} failed: {exc}')
                raise
            status, details = 'space deferred', str(exc)
        _report_status(name, status, details)
        if status in ('deadline deferred', 'space deferred'):
            break
