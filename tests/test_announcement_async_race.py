"""Exercise announcement retries and publication without contacting exchanges."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import cast
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from src.api.pkgs.data import DataAPI
from src.data.crawler.announcement.agent import AnnouncementAgent
from src.data.crawler.announcement.async_race import AsyncProxyRaceExecutor
from src.data.crawler.announcement.fetcher_task import FetcherTask
from src.proj import Base
from src.proj.util.web.proxy.ppool import AsyncAdaptiveProxyPool


def task(exchange: str, day: int, *responses):
    return SimpleNamespace(
        title=f'{exchange}/{day}', exchange=exchange, url=exchange, start=day, end=day,
        exporter=Mock(), persist_payload=Mock(), fetch_payload_async=AsyncMock(side_effect=responses),
    )


class AnnouncementRaceTest(IsolatedAsyncioTestCase):
    def pool(self, *, sse=1, bse=0):
        proxies = {'sse': SimpleNamespace(valid_count=sse), 'bse': SimpleNamespace(valid_count=bse)}
        return SimpleNamespace(
            proxies=proxies, release_async=AsyncMock(), refresh_exhausted_url=AsyncMock(),
            acquire_async=AsyncMock(side_effect=lambda url, wait: (
                SimpleNamespace(url='proxy') if proxies[url].valid_count else None
            )),
        )

    async def test_partial_exchange_failure_still_persists_other_exchange(self):
        pool = self.pool()
        bse = task('bse', 20261213)
        sse = task('sse', 20261213, [])
        with patch.object(FetcherTask, 'tasks_flat', return_value=[bse, sse]), patch.object(
            AnnouncementAgent, 'get_async_proxy_pool', return_value=pool,
        ):
            flag = await AnnouncementAgent._run_with_proxy_async(20261213, 20261213, workers=1)
        self.assertEqual(flag, Base.UpdateFlag.FAILED)
        bse.persist_payload.assert_not_called()
        sse.persist_payload.assert_called_once_with([])
        pool.refresh_exhausted_url.assert_awaited_once_with('bse')

    async def test_trial_failure_then_empty_success_has_no_final_error(self):
        pool = self.pool()
        sse = task('sse', 20261213, TimeoutError('temporary'), [])
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool))
        result = await executor.run_exchange_tasks([cast(FetcherTask, sse)], workers=1)
        self.assertTrue(result['ok'])
        self.assertEqual(result['errors'], {})
        self.assertEqual(result['results'], {sse.title: []})

    async def test_refresh_exception_preserves_results_from_the_same_exchange(self):
        pool = self.pool()
        first = task('sse', 20261213)
        second = task('sse', 20261214)

        def fetch_then_exhaust(*args, **kwargs):
            pool.proxies['sse'].valid_count = 0
            return []

        first.fetch_payload_async.side_effect = fetch_then_exhaust
        pool.refresh_exhausted_url.side_effect = OSError('proxy discovery unavailable')
        with patch.object(FetcherTask, 'tasks_flat', return_value=[first, second]), patch.object(
            AnnouncementAgent, 'get_async_proxy_pool', return_value=pool,
        ):
            flag = await AnnouncementAgent._run_with_proxy_async(20261213, 20261214, workers=1)
        self.assertEqual(flag, Base.UpdateFlag.FAILED)
        first.persist_payload.assert_called_once_with([])
        second.persist_payload.assert_not_called()
        pool.refresh_exhausted_url.assert_awaited_once_with('sse')

    async def test_exhausted_exchange_refreshes_once_then_resumes(self):
        pool = self.pool()
        bse = task('bse', 20261213, [])

        def redistribute(url):
            pool.proxies[url].valid_count = 1

        pool.refresh_exhausted_url.side_effect = redistribute
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool))
        result = await asyncio.wait_for(executor.run_exchange_tasks([cast(FetcherTask, bse)], workers=1), 2)
        self.assertTrue(result['ok'])
        self.assertEqual(bse.fetch_payload_async.await_count, 1)
        pool.refresh_exhausted_url.assert_awaited_once_with('bse')

    async def test_repeated_request_error_has_a_finite_attempt_limit(self):
        pool = self.pool()
        sse = task('sse', 20261213, TimeoutError('first'), TimeoutError('second'))
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool), max_replicas_per_task=1)
        result = await asyncio.wait_for(executor.run_exchange_tasks([cast(FetcherTask, sse)]), 2)
        self.assertFalse(result['ok'])
        self.assertEqual(result['results'], {})
        self.assertIn('attempt limit reached', str(result['errors'][sse.title]))
        self.assertEqual(str(result['errors'][sse.title].__cause__), 'second')
        pool.refresh_exhausted_url.assert_not_awaited()


class AnnouncementDailyStatusTest(TestCase):
    def test_incomplete_announcement_update_fails_data_update(self):
        with patch('src.api.pkgs.data.wrap_update', side_effect=[
            None, None, None, None, Base.UpdateFlag.FAILED,
        ]):
            with self.assertRaisesRegex(RuntimeError, 'Announcement update incomplete'):
                DataAPI.update()
