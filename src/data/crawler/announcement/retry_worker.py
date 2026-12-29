"""Retry missing exchange days through serial proxies, then direct, under one lock."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from src.proj import Logger
from src.proj.util.web.proxy.ppool import WorkingProxies
from src.shared.file_ops import atomic_json

from .const import ExchangeType
from .fetcher_task import FetcherTask
from .recovery import Partition, announcement_lock, serial_proxy_limit

__all__ = ['recover_partitions']

_PROXY_SECONDS = 45
_DIRECT_SECONDS = 90
_COMPLETE = frozenset({'existing', 'direct', 'proxy'})


async def _recover(job: Partition, *, force: bool = False, direct: bool = False) -> str:
    """Attempt one route. A forced retry must replace even a fresh file."""
    day = job['date']
    task = FetcherTask(ExchangeType(job['exchange']), day, day)
    if not force and task.should_be_skipped:
        return 'existing'
    status = 'no usable proxy'
    proxies: list[str | None] = [None] if direct else [*job['proxies']]
    for proxy in proxies:
        try:
            async with asyncio.timeout(_DIRECT_SECONDS if proxy is None else _PROXY_SECONDS):
                payload = await task.fetch_date_async(proxy)
            if isinstance(payload, Exception):
                raise payload
        except Exception as exc:
            status = type(exc).__name__
            continue
        if any(row.exchange != task.exchange or row.date != day for row in payload):
            status = 'unexpected rows'
            continue
        try:
            task.exporter.save_data(payload, day, day, missing_only=not force)
            if task.should_be_skipped:
                return 'direct' if proxy is None else 'proxy'
        except Exception as exc:
            Logger.warning(f"Announcement partition write | {job['exchange'].upper()}/{day} | {type(exc).__name__}")
        return 'write failed'
    return status


async def _discover(exchange: str, attempted: list[str]) -> list[str]:
    proxies = await asyncio.to_thread(
        WorkingProxies.get, ExchangeType(exchange).exchange_url, attempted,
        detail_level='simple', max_round=1, fresh=True,
    )
    return proxies.to_urls()


async def recover_partitions(jobs: list[Partition], *, force_day: int | None = None) -> list[str]:
    """Finish the proxy phase for all partitions before opening any direct connection."""
    limit = serial_proxy_limit()
    discovered: dict[str, list[str]] = {}
    statuses: list[str] = []
    for job in jobs:
        exchange, day = job['exchange'], job['date']
        force = day == force_day
        proxies = list(dict.fromkeys(job['proxies']))[:limit]
        attempt = job.copy()
        attempt['proxies'] = proxies
        try:
            status = await _recover(attempt, force=force)
            if status not in _COMPLETE and status != 'write failed' and len(proxies) < limit:
                if exchange not in discovered:
                    try:
                        discovered[exchange] = await _discover(exchange, proxies)
                    except Exception as exc:
                        Logger.warning(f'Announcement serial discovery | {exchange.upper()} | {type(exc).__name__}')
                        discovered[exchange] = []
                fresh = [proxy for proxy in discovered[exchange] if proxy not in proxies][:limit - len(proxies)]
                if fresh:
                    # Consume this exchange's verified pool before discovering for another exchange.
                    attempt['proxies'] = fresh
                    status = await _recover(attempt, force=force)
        except Exception as exc:
            status = type(exc).__name__
        statuses.append(status)
        Logger.info(f'Announcement serial proxy | {exchange.upper()}/{day} | {status}')

    for i, job in enumerate(jobs):
        if statuses[i] in _COMPLETE or statuses[i] == 'write failed':
            continue
        try:
            statuses[i] = await _recover(job, force=job['date'] == force_day, direct=True)
        except Exception as exc:
            statuses[i] = type(exc).__name__
        Logger.info(f"Announcement direct fallback | {job['exchange'].upper()}/{job['date']} | {statuses[i]}")
    return statuses


async def _run(jobs: list[Partition]) -> dict[str, str | bool]:
    statuses = await recover_partitions(jobs)
    count = sum(status in _COMPLETE for status in statuses)
    results = [f"{job['exchange']}/{job['date']}={status}" for job, status in zip(jobs, statuses, strict=True)]
    summary = f'Announcement recovery {count}/{len(jobs)} complete: ' + ', '.join(results)
    return {'ok': count == len(jobs), 'summary': summary}


def _main(folder: Path) -> None:
    source = folder / 'jobs.json'
    try:
        payload = source.read_bytes()
        source.unlink()
    except FileNotFoundError:
        # Another owner (including a failed dispatcher) publishes the only result.
        return
    try:
        with announcement_lock():
            report = asyncio.run(_run(json.loads(payload)))
    except Exception as exc:
        report = {'ok': False, 'summary': f'Announcement recovery failed ({type(exc).__name__})'}
    atomic_json(folder / 'result.json', report)


if __name__ == '__main__':
    _main(Path(sys.argv[1]))
