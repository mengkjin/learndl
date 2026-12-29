"""Refresh the target announcement day and summarize the stored partitions for daily runs."""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
from time import monotonic
from typing import TypedDict

import portalocker

from src.proj import CALENDAR, Load, Logger
from src.shared.file_ops import atomic_json

from .agent import AnnouncementAgent
from .const import BJTZ, ExchangeType
from .fetcher_task import FetcherTask
from .recovery import DailyRecovery, announcement_lock, current_recovery
from .retry_worker import _recover
from .util import AnnouncementExporter

__all__ = ['run_scheduled', 'log_summary']


class _Partition(TypedDict):
    rows: int
    stamp: list[int]
    route: str
    added: int


def _count(task: FetcherTask) -> int:
    path = task.exporter.export_path(task.start)
    rows = Load.df(path, key_column=None, missing_ok=False)
    keys = AnnouncementExporter.DEDUPE_SUBSET
    if not {*keys, 'date'}.issubset(rows) or not (
        rows.exchange.eq(task.exchange) & rows.date.eq(task.start)
    ).fillna(False).all():
        raise ValueError('Invalid announcement partition')
    return len(rows.drop_duplicates(subset=keys))


async def _refresh(day: int, start: int) -> bool:
    started = monotonic()
    recovery = DailyRecovery()
    targets = [FetcherTask(exchange, day, day) for exchange in ExchangeType]
    before = {t.exchange.value: t.exporter.stamp(day) for t in targets}
    counts = {t.exchange.value: _count(t) if before[t.exchange.value] else 0 for t in targets}
    path = AnnouncementExporter.receipt_path(day)
    # Keep the original stamps eligible for a daily retry after an interrupted scheduled run.
    atomic_json(path, dict(day=day, retry=before, status='started'))
    try:
        await AnnouncementAgent._run_with_proxy_async(start, day, force_update=1, recovery=recovery)
    except Exception as exc:
        Logger.warning(f'Announcement first pass interrupted ({type(exc).__name__}). Retrying pending partitions.')

    # A prior file (even one written after midnight) cannot prove this refresh succeeded.
    for task in targets:
        if task.exporter.stamp(day) == before[task.exchange.value]:
            recovery.pending.setdefault(task.title, task)
    routes: dict[str, str] = {}
    failures: list[str] = []
    jobs = recovery.jobs()
    for job in jobs:
        exchange, date = job['exchange'], job['date']
        try:
            result = await _recover(job, force=date == day)
        except Exception as exc:
            result = type(exc).__name__
        if date == day:
            routes[exchange] = result
        if result not in ('proxy', 'direct', 'existing'):
            failures.append(f'{exchange}/{date}')
        Logger.info(f'Announcement serial recovery | {exchange.upper()}/{date} | {result}')

    partitions: dict[str, _Partition] = {}
    retry: dict[str, list[int]] = {}
    for task in targets:
        key = task.exchange.value
        stamp = task.exporter.stamp(day)
        route = routes.get(key, 'parallel')
        try:
            if not stamp or stamp == before[key] or route not in ('parallel', 'proxy', 'direct'):
                raise ValueError('Missing replacement')
            rows = _count(task)
            if rows < counts[key] or not task.should_be_skipped:
                raise ValueError('Invalid merged partition')
            partitions[key] = _Partition(rows=rows, stamp=stamp, route=route, added=rows - counts[key])
        except Exception as exc:
            Logger.warning(f'Announcement refresh unverified | {key.upper()}/{day} | {type(exc).__name__}')
            retry[key] = stamp
    ok = not retry and not failures
    atomic_json(path, dict(day=day, retry=retry, status='complete' if ok else 'incomplete',
                           partitions=partitions, failures=failures, first_pass_failed=len(jobs),
                           recovered=len(jobs) - len(failures), seconds=round(monotonic() - started, 2),
                           finished=datetime.now(BJTZ).isoformat(timespec='seconds')))
    return ok


def run_scheduled(day: int) -> bool:
    """Keep one independent lock from parallel discovery through the final serial write."""
    start, end = CALENDAR.update_schedule(AnnouncementAgent.START_DATE, day, key='crawler_announcement')
    if end != day or start > day:
        raise ValueError(f'Announcement target outside update window: {day}')
    try:
        with announcement_lock():
            ok = asyncio.run(_refresh(day, start))
            log_summary(day)
            return ok
    except portalocker.exceptions.LockException:
        Logger.warning(f'Announcement refresh incomplete for {day}: another download is active')
        return False


def log_summary(day: int, *, skipped: bool = False) -> None:
    """Read only three target files. Missing or outdated receipts never imply a successful fetch."""
    try:
        receipt = json.loads(AnnouncementExporter.receipt_path(day).read_bytes())
        if receipt['day'] != day:
            raise ValueError('Wrong receipt date')
        if receipt['status'] == 'started':
            Logger.warning(f'Announcement refresh {day} has no final receipt yet')
        else:
            Logger.info(f"Scheduled announcement refresh {day} | {receipt['status']} at {receipt['finished']} "
                        f"| duration={receipt['seconds']}s | first-pass failures={receipt['first_pass_failed']} "
                        f"| serial recovery={receipt['recovered']} | unresolved={receipt['failures']}")
        partitions = receipt.get('partitions', {})
    except FileNotFoundError:
        partitions = {}
    except Exception as exc:
        Logger.warning(f'Announcement receipt unavailable for {day} ({type(exc).__name__})')
        partitions = {}

    total = 0
    missing = []
    recovery = current_recovery.get()
    for exchange in ExchangeType:
        task = FetcherTask(exchange, day, day)
        key = exchange.value
        try:
            stamp = task.exporter.stamp(day)
            if not stamp:
                raise FileNotFoundError
            count = _count(task)
            total += count
            updated = datetime.fromtimestamp(stamp[-1] / 1e9, BJTZ).isoformat(timespec='seconds')
            entry = partitions.get(key, {})
            route, added = 'untracked', 'unknown'
            refreshed = recovery.updated.get(task.title) if recovery else None
            if refreshed and refreshed[0] == stamp:
                route, added = 'daily parallel', refreshed[1]
            elif entry.get('stamp') == stamp and entry.get('rows') == count:
                route, added = entry['route'], entry['added']
            if not task.should_be_skipped:
                missing.append(key)
                route = 'refresh required'
            Logger.info(f'Announcements {key.upper()}/{day} | rows={count} | new={added} '
                        f'| route={route} | updated={updated}')
        except Exception as exc:
            missing.append(key)
            Logger.warning(f'Announcements {key.upper()}/{day} unavailable ({type(exc).__name__})')
    action = 'download skipped' if skipped else 'partition check'
    log = Logger.warning if missing else Logger.info
    log(f'Announcements {day} | {action} | total stored={total} | missing or stale={len(missing)} '
        f'| pending={",".join(missing) or "none"}')
