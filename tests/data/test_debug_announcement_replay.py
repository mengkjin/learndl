"""Offline cross-exchange race checks, including deliberate regressions confined to mocks."""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from src.data.crawler.announcement import agent
from src.data.crawler.announcement.agent import AnnouncementAgent
from src.data.crawler.announcement.fetcher_task import FetcherTask
from src.data.crawler.announcement.recovery import DailyRecovery
from src.proj import Base

__all__ = ['AnnouncementReplayTest', 'exercise']


@dataclass
class Trace:
    flag: object
    overlap: int
    peak: Counter[str]
    requests: Counter[str]
    writes: Counter[str]
    pending: set[str]
    finished: dict[str, float]
    elapsed: float


async def _serial(*jobs, return_exceptions):
    return [await job for job in jobs]


async def exercise(scenario: str, mutation: str = '') -> Trace:
    """Use the real first-round driver and executor. No network, discovery or partition writes."""
    day = 20261221
    active: Counter[str] = Counter()
    peak: Counter[str] = Counter()
    requests: Counter[str] = Counter()
    writes: Counter[str] = Counter()
    finished: dict[str, float] = {}
    peers_published = asyncio.Event()
    overlap = 0
    names = ['bse', 'sse', 'szse']
    tasks = []
    start = asyncio.get_running_loop().time()

    def fixture(name):
        async def fetch(proxy, *, attempt_id):
            nonlocal overlap
            requests[name] += 1
            active[name] += 1
            peak[name] = max(peak[name], active[name])
            overlap = max(overlap, sum(n > 0 for n in active.values()))
            try:
                if name == 'bse' and scenario == 'slow':
                    # Hold BSE until both peers publish. Bound the wait so a serial driver
                    # can finish and fail the overlap and publication-order assertions.
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(peers_published.wait(), timeout=.5)
                else:
                    await asyncio.sleep(.002)
                if name == 'bse' and scenario == 'failure':
                    raise TimeoutError('offline')
                return []
            finally:
                active[name] -= 1

        def publish(payload):
            if mutation == 'missing' and name == 'sse':
                return
            writes[name] += 1
            finished[name] = asyncio.get_running_loop().time() - start
            if 'sse' in finished and 'szse' in finished:
                peers_published.set()

        return SimpleNamespace(title=f'{name}/{day}', start=day, end=day, exchange=name, url=name,
                               fetch_payload_async=fetch, persist_payload=publish, exporter=Mock())

    tasks = [fixture(name) for name in names if not (scenario == 'completed' and name == 'bse')]
    proxies = {name: SimpleNamespace(valid_count=0 if name == 'bse' and scenario == 'zero' else 10) for name in names}

    async def acquire(url, **kwargs):
        return SimpleNamespace(url=url) if proxies[url].valid_count else None

    pool = SimpleNamespace(proxies=proxies, acquire_async=acquire, release_async=AsyncMock(),
                           refresh_exhausted_url=AsyncMock())
    recovery = DailyRecovery()
    scheduler = SimpleNamespace(gather=_serial if mutation == 'serial' else asyncio.gather)
    with (patch.object(agent, 'asyncio', scheduler), patch.object(FetcherTask, 'tasks_flat', return_value=tasks),
          patch.object(AnnouncementAgent, 'get_async_proxy_pool', return_value=pool),
          patch.object(AnnouncementAgent.logger, 'stdout')):
        flag = await asyncio.wait_for(AnnouncementAgent._run_with_proxy_async(day, day, recovery=recovery), timeout=3)
    if mutation == 'swallow':
        flag = Base.UpdateFlag.SUCCESS
    return Trace(flag, overlap, peak, requests, writes, set(recovery.pending), finished,
                 asyncio.get_running_loop().time() - start)


class AnnouncementReplayTest(IsolatedAsyncioTestCase):
    def check_contract(self, result: Trace, scenario: str):
        failed = scenario in {'failure', 'zero'}
        successful = {'sse', 'szse'} if failed or scenario == 'completed' else {'sse', 'szse', 'bse'}
        self.assertEqual(result.flag, Base.UpdateFlag.FAILED if failed else Base.UpdateFlag.SUCCESS)
        self.assertEqual(result.pending, {'bse/20261221'} if failed else set())
        self.assertEqual(result.writes, Counter(successful))
        self.assertEqual(result.overlap, 2 if scenario in {'zero', 'completed'} else 3)
        for name in successful:
            self.assertEqual((result.peak[name], result.requests[name]), (5, 5))
        if scenario in {'zero', 'completed'}:
            self.assertEqual(result.requests['bse'], 0)
        if scenario == 'slow':
            self.assertLess(max(result.finished[s] for s in ('sse', 'szse')), result.finished['bse'])

    async def test_real_driver_keeps_independent_exchanges_and_exact_receipts(self):
        for scenario in ('normal', 'slow', 'failure', 'zero', 'completed'):
            with self.subTest(scenario=scenario):
                self.check_contract(await exercise(scenario), scenario)

    async def test_same_contract_detects_three_bad_fixes(self):
        for mutation, scenario in [('serial', 'slow'), ('swallow', 'failure'), ('missing', 'normal')]:
            trace = await exercise(scenario, mutation)
            with self.subTest(mutation=mutation), self.assertRaises(AssertionError):
                self.check_contract(trace, scenario)
