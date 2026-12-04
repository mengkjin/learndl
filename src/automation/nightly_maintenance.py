"""Run resumable maintenance handlers under one stable schedule."""
from __future__ import annotations

__all__ = [
    'HISTORY_COMPLETE',
    'HISTORY_NOTICE_DEFERRED',
    'HANDLERS',
    'rcquant_minutes',
    'run_alt_minute_backfill',
    'run',
]

from collections.abc import Callable
from contextlib import ExitStack, closing
from datetime import datetime
from hashlib import sha256
import os
import sqlite3
import time
from zoneinfo import ZoneInfo

import polars as pl
import portalocker
import yaml

from src.automation.scheduling.nightly_window import load_window, manual_nightly_slot
from src.proj import Logger, MACHINE, PATH

HISTORY_COMPLETE = 'history complete'
HISTORY_NOTICE_DEFERRED = 'history notice deferred'


def _disk_reserve_gib() -> int:
    reserve = yaml.safe_load((PATH.main / 'configs/automation/nightly.yaml').read_text()).get('disk_reserve_gib', 50)
    if type(reserve) is not int or reserve < 0:
        raise ValueError('nightly disk_reserve_gib must be a nonnegative integer')
    return reserve


def rcquant_minutes(guard, slot: float) -> tuple[str, str]:
    from src.data.download.other_source.rcquant import bar_min
    from src.data.download.other_source.rcquant.initializer import QuotaExceeded, download_quota_day
    from src.data.download.other_source.rcquant.sec_none_migration import EveningEnded, Migration, REPAIR
    from src.data.download.other_source.rcquant.sec_native_revision import DATE, REVISION, redownload_flagged_days
    from src.data.download.other_source.rcquant.sec_storage_recovery import recover_storage, transcode_periods
    from src.data.download.other_source.rcquant.storage import GIB, SpaceDeferred, disk_full

    reserve = _disk_reserve_gib()

    root = bar_min.RQ_PATH
    state = root / '.sec_none_migration'
    state.mkdir(parents=True, exist_ok=True)
    night = datetime.fromtimestamp(slot, ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    with (portalocker.Lock(state / 'migration.lock', timeout=0), closing(sqlite3.connect(state / 'progress.sqlite')) as db,
          ExitStack() as scope):
        job = Migration(root, PATH.miscel / 'exfactor', db, started_at=None)
        job.guard = guard
        job.reserve_bytes = reserve * GIB
        Logger.info(f'Nightly RCQuant Polars {pl.__version__}, threads={pl.thread_pool_size()}', vb_level=0)
        old = job.read('manifest', 'history') or {}
        published = sum(1 for _ in db.execute('SELECT item FROM checkpoints WHERE stage=?', (f'{REPAIR}_done',)))
        prepared = db.execute(
            'SELECT count(*) FROM checkpoints p WHERE p.stage=? AND NOT EXISTS '
            '(SELECT 1 FROM checkpoints d WHERE d.stage=? AND d.item=p.item)',
            (f'{REPAIR}_prepared', f'{REPAIR}_done'),
        ).fetchone()[0]
        total = len(old.get('dates', [])) + len(old.get('missing', [])) + len(old.get('mapping_errors', {}))
        job.history_progress = (published, total)
        Logger.info(f'Nightly RCQuant reused ledger {state / "progress.sqlite"}, '
                    f'{published} published, {prepared} staged, {max(0, total-published)} pending', vb_level=0)
        reason = 'staging cleanup and secmin compression'
        try:
            recover_storage(job)
            if job.read('quota_exhausted', night):
                scope.callback(download_quota_day.reset, download_quota_day.set(night))
            reason = 'historical minute publication blocks downstream'
            guard()
            source_receipt = job.read(f'{REVISION}_done', DATE)
            history_stage = f'{REVISION}_history'
            recorded = job.read(history_stage, 'dates')
            dates = recorded if recorded and all(job.minute_path(day).is_file() for day in recorded) else None
            if dates is None:
                dates = job.run(revised_dates=(DATE,) if source_receipt else (), rebuild=False)
                if dates is None:
                    return 'waiting on data', f'{reason}, history {job.history_progress}'
                job.mark(history_stage, 'dates', dates)
            job.history_progress = (len(dates), len(dates))
            if job.read(history_stage, 'downstream_handoff') != dates:
                from src.proj.util.web.emailer import Email

                reason = 'historical minute completion email'
                message = (
                    f'已完成 {len(dates)} 个交易日的 RCQuant 历史分钟迁移'
                    f'（{dates[0]} 至 {dates[-1]}）。本轮在下游重算前退出。'
                    '下一次手动或定时运行会先补齐专项不复权分钟线，再重算特征、因子和 DataBlock。'
                )
                digest = sha256(','.join(map(str, dates)).encode()).hexdigest()
                if not Email.enqueue_once('RCQuant 历史分钟迁移完成', message,
                                          delivery_id=f'nightly:{REPAIR}:{REVISION}:{digest}'):
                    return HISTORY_NOTICE_DEFERRED, '邮件队列尚不可用，下次运行会先重试入队。'
                job.mark(history_stage, 'downstream_handoff', dates)
                return HISTORY_COMPLETE, message
            reason = 'RCQuant flagged-date native refresh blocks downstream'
            refreshed = redownload_flagged_days(job)
            if refreshed is None:
                return 'waiting on data', reason
            reason = 'trade minute Feather LZ4 conversion before downstream replay'
            guard()
            transcode_periods(job, dates)
            guard()
            from src.data.download.other_source.rcquant.sec_minute_downstream import rebuild_minute_consumers
            reason = f'downstream replay, native audit {state / REVISION}'
            Logger.info('Nightly RCQuant entering downstream replay', vb_level=0)
            if not rebuild_minute_consumers(job, dates, source_receipt, refreshed=refreshed):
                return 'waiting on data', reason
            return 'complete', f'{len(dates)} history dates and all downstream stages complete'
        except QuotaExceeded as exc:
            job.mark('quota_exhausted', night)
            return 'quota deferred', f'{exc}, {reason}, history {job.history_progress}'
        except EveningEnded:
            return 'deadline deferred', f'{reason}, history {job.history_progress}'
        except SpaceDeferred as exc:
            return 'space deferred', f'{reason}, {exc}, history {job.history_progress}'
        except Exception as exc:
            if disk_full(exc):
                return 'space deferred', f'{reason}, {exc}, history {job.history_progress}'
            raise


def _factor_formula_repair(guard, slot: float) -> tuple[str, str]:
    from src.automation.nightly_factor_repair import factor_formula_repair

    return factor_formula_repair(guard, slot, _disk_reserve_gib())


def _rcquant_alt_minutes(guard: Callable[[], None], slot: float) -> tuple[str, str]:
    from src.data.download.other_source.rcquant import bar_min
    from src.data.download.other_source.rcquant.alt_minute_backfill import ALT_QUOTA_REACHED, backfill_alt_minutes
    from src.data.download.other_source.rcquant.sec_none_migration import Migration
    from src.data.download.other_source.rcquant.storage import GIB

    night = datetime.fromtimestamp(slot, ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    state = bar_min.RQ_PATH / '.sec_none_migration'
    state.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state / 'progress.sqlite')) as db:
        job = Migration(bar_min.RQ_PATH, PATH.miscel / 'exfactor', db, started_at=None)
        if job.read('quota_exhausted', night):
            return ALT_QUOTA_REACHED, f'RcQuant quota exceeded earlier on {night} (Asia/Shanghai)'
        status, details = backfill_alt_minutes(guard, _disk_reserve_gib() * GIB)
        if status == ALT_QUOTA_REACHED:
            job.mark('quota_exhausted', night)
        return status, details


HANDLERS = {
    'rcquant_alt_minutes': _rcquant_alt_minutes,
    'rcquant_minutes': rcquant_minutes,
    'factor_formula_repair': _factor_formula_repair,
}


def _check_deadline(cutoff: float) -> None:
    if time.time() >= cutoff:
        from src.data.download.other_source.rcquant.sec_none_migration import EveningEnded

        raise EveningEnded


def _report_status(name: str, status: str, details: str) -> None:
    from src.data.download.other_source.rcquant.alt_minute_backfill import ALT_QUOTA_REACHED

    summary = f'Nightly {name} {status}, {details}'
    if status in (ALT_QUOTA_REACHED, 'quota deferred', 'deadline deferred', 'space deferred',
                  'waiting on data', HISTORY_NOTICE_DEFERRED):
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
    Logger.info(f'Nightly maintenance checkpoint cutoff {datetime.fromtimestamp(cutoff, ZoneInfo("Asia/Shanghai"))}',
                vb_level=0)
    if set(window.tasks) - HANDLERS.keys() or len(set(window.tasks)) != len(window.tasks):
        raise ValueError('Unknown or duplicate nightly maintenance tasks')

    def guard():
        _check_deadline(cutoff)

    for name in window.tasks:
        try:
            guard()
            status, details = HANDLERS[name](guard, slot)
        except EveningEnded:
            status, details = 'deadline deferred', 'before starting the next task'
        except Exception as exc:
            if not disk_full(exc):
                Logger.conclude(f'Nightly {name} failed: {exc}')
                raise
            status, details = 'space deferred', str(exc)
        _report_status(name, status, details)
        if status in (HISTORY_COMPLETE, HISTORY_NOTICE_DEFERRED, 'deadline deferred', 'space deferred'):
            break
