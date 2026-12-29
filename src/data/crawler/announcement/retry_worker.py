"""Retry missing exchange days serially and publish one result even after daily exit."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from src.shared.file_ops import atomic_json

from .const import ExchangeType
from .fetcher_task import FetcherTask
from .recovery import Partition, announcement_lock

__all__ = []

_PROXY_SECONDS = 45
_DIRECT_SECONDS = 90


async def _recover(job: Partition, *, force: bool = False) -> str:
    """The caller owns the crawler lock. A forced retry must replace even a fresh file."""
    day = job['date']
    task = FetcherTask(ExchangeType(job['exchange']), day, day)
    for proxy in [*job['proxies'], None]:
        if not force and task.should_be_skipped:
            return 'existing'
        try:
            async with asyncio.timeout(_DIRECT_SECONDS if proxy is None else _PROXY_SECONDS):
                payload = await task.fetch_date_async(proxy)
            if isinstance(payload, Exception):
                raise payload
        except Exception as exc:
            if proxy is None:
                return type(exc).__name__
            continue
        if any(row.exchange != task.exchange or row.date != day for row in payload):
            if proxy is None:
                return 'unexpected rows'
            continue
        task.exporter.save_data(payload, day, day, missing_only=not force)
        if not task.should_be_skipped:
            return 'write failed'
        return 'direct' if proxy is None else 'proxy'
    return 'no response'


async def _run(jobs: list[Partition]) -> dict[str, str | bool]:
    results: list[str] = []
    count = 0
    for job in jobs:
        try:
            status = await _recover(job)
        except Exception as exc:
            status = type(exc).__name__
        count += int(status in ('existing', 'direct', 'proxy'))
        results.append(f"{job['exchange']}/{job['date']}={status}")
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
