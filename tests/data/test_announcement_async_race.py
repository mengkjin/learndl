"""Exercise announcement retries and publication without contacting exchanges."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from src.api.pkgs import data, update
from src.data.crawler.announcement.agent import AnnouncementAgent
from src.data.crawler.announcement.async_race import AsyncProxyRaceExecutor
from src.data.crawler.announcement.const import BJTZ
from src.data.crawler.announcement.fetcher_task import FetcherTask
from src.data.crawler.announcement.util import AnnouncementExporter
from src.data.update.updater import CoreDataUpdater, CustomDataUpdater, SellsideDataUpdater
from src.proj import Base, CALENDAR
from src.proj.util.web.proxy.core import ProxySet, ProxyStats, ProxyStatsSet
from src.proj.util.web.proxy.ppool import AsyncAdaptiveProxyPool, ProxyCache, ProxyFinder, ProxyVerifier, WorkingProxies
from src.res.factor.api import RiskModelUpdater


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
            acquire_async=AsyncMock(side_effect=lambda url, wait, previously_tried: (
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

    async def test_daily_default_races_five_replicas_for_the_same_date(self):
        sse = task('sse', 20261217)
        active = 0
        peak = 0

        async def fetch(proxy, *, attempt_id):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return []
            finally:
                active -= 1

        sse.fetch_payload_async.side_effect = fetch
        with (patch.object(FetcherTask, 'tasks_flat', return_value=[sse]),
              patch.object(AnnouncementAgent, 'get_async_proxy_pool', return_value=self.pool(sse=10))):
            flag = await AnnouncementAgent._run_with_proxy_async(20261217, 20261217)

        self.assertEqual(flag, Base.UpdateFlag.SUCCESS)
        self.assertEqual(peak, 5)
        sse.persist_payload.assert_called_once_with([])

    async def test_retries_prefer_an_address_the_task_has_not_tried(self):
        with patch.object(ProxyStats, '_instances', {}):
            candidates = ProxyStatsSet(['http://192.0.2.10:8080', 'http://192.0.2.20:8080'])
        pool = self.pool(sse=2)
        pool.acquire_async.side_effect = lambda url, wait, previously_tried: candidates.pick_one(
            previously_tried=previously_tried,
        )
        sse = task('sse', 20261213, TimeoutError('first'), [])
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool))

        result = await executor.run_exchange_tasks([cast(FetcherTask, sse)], workers=1)

        self.assertTrue(result['ok'])
        addresses = [call.args[0] for call in sse.fetch_payload_async.await_args_list]
        self.assertEqual(set(addresses), set(candidates.to_urls()))


class AnnouncementDiscoveryTest(TestCase):
    def test_fresh_discovery_queries_the_provider_without_reusing_cached_candidates(self):
        candidates = ProxySet(['http://192.0.2.10:8080'])
        with (patch.object(ProxyCache, 'get_cached_proxies') as cached,
              patch.object(ProxyCache, 'update'),
              patch.object(ProxyFinder, 'find', return_value=candidates) as find,
              patch.object(ProxyVerifier, 'unverified_proxies', return_value=candidates),
              patch.object(ProxyVerifier, 'parallel_verification', return_value=candidates)):
            result = WorkingProxies.get('https://example.com', fresh=True, min_count=1)

        self.assertEqual(result.to_urls(), candidates.to_urls())
        find.assert_called_once_with(use_cache=False)
        cached.assert_not_called()

    def test_fresh_discovery_stops_after_five_rounds_of_repeated_addresses(self):
        old = ['http://192.0.2.10:8080']
        repeats = ProxySet(['socks5://192.0.2.10:8080'])
        with (patch.object(ProxyFinder, 'find', return_value=repeats) as find,
              patch.object(ProxyVerifier, 'parallel_verification') as verify):
            result = WorkingProxies.get('https://example.com', old, fresh=True)

        self.assertFalse(result)
        self.assertEqual(find.call_count, 5)
        self.assertTrue(all(call.kwargs == {'use_cache': False} for call in find.call_args_list))
        verify.assert_not_called()

    def test_fifth_discovery_round_can_add_a_new_endpoint(self):
        old = ['http://192.0.2.10:8080']
        first = 'http://192.0.2.20:8080'
        fifth = 'http://192.0.2.30:8080'
        batches = [ProxySet([*old, first])] * 4 + [ProxySet([*old, first, fifth])]

        def verify(candidates, target_url, timeout, *, fast_test, workers, dummy):
            return ProxySet(proxy for proxy in candidates if proxy.url == fifth)

        with (patch.object(ProxyFinder, 'find', side_effect=batches),
              patch.object(ProxyCache, 'update') as cache,
              patch.object(ProxyVerifier, 'parallel_verification', side_effect=verify) as checked):
            result = WorkingProxies.get('https://example.com', old, fresh=True)

        self.assertEqual(result.to_urls(), [fifth])
        self.assertEqual([call.args[0].to_urls() for call in checked.call_args_list], [[first], [fifth], [fifth]])
        cache.assert_called_once_with('https://example.com', result)


class AnnouncementScheduleTest(TestCase):
    def test_today_and_yesterday_are_reused_after_the_required_download(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def partition(exporter, day):
                return root / f'{exporter.exchange}-{day}.feather'

            def write(exchange, day, now):
                exporter = AnnouncementExporter(exchange)
                exporter.save_data([], day, day)
                timestamp = now.timestamp()
                os.utime(partition(exporter, day), (timestamp, timestamp))

            evening = datetime(2026, 12, 17, 18, 30, tzinfo=BJTZ)
            next_morning = datetime(2026, 12, 18, 8, 0, tzinfo=BJTZ)
            next_evening = datetime(2026, 12, 18, 23, 0, tzinfo=BJTZ)
            with (patch.object(AnnouncementExporter, 'export_path', autospec=True, side_effect=partition),
                  patch.object(CALENDAR, 'now', return_value=evening) as now,
                  patch.object(CALENDAR, 'update_to', return_value=20261217) as cutoff):
                for exchange in ('sse', 'szse'):
                    write(exchange, 20261217, evening)
                self.assertEqual([task.title for task in FetcherTask.tasks_flat(20261217, 20261217)],
                                 ['bse 20261217~20261217'])

                now.return_value = next_morning
                self.assertEqual(len(FetcherTask.tasks_flat(20261217, 20261217)), 3)
                for exchange in ('sse', 'szse'):
                    write(exchange, 20261217, next_morning)
                self.assertEqual([task.title for task in FetcherTask.tasks_flat(20261217, 20261217)],
                                 ['bse 20261217~20261217'])

                now.return_value = next_evening
                cutoff.return_value = 20261218
                self.assertEqual([task.title for task in FetcherTask.tasks_flat(20261217, 20261217)],
                                 ['bse 20261217~20261217'])
                self.assertEqual(len(FetcherTask.tasks_flat(20261216, 20261216)), 3)
                write('sse', 20261216, evening)
                self.assertEqual(len(FetcherTask.tasks_flat(20261216, 20261216)), 2)
                self.assertEqual(len(FetcherTask.tasks_flat(20261217, 20261217, redownload=True)), 3)


class AnnouncementDailyStatusTest(TestCase):
    def test_daily_reports_announcement_errors_and_continues(self):
        for failure in (None, TimeoutError('exchange request timed out')):
            with self.subTest(failure=failure), ExitStack() as stack:
                stack.enter_context(patch.object(update, 'MACHINE', SimpleNamespace(updatable=True)))
                stack.enter_context(patch.object(update.CALENDAR, 'update_to', return_value=20261217))
                stack.enter_context(patch.object(
                    update.DiskTTLCache, 'get', return_value=SimpleNamespace(valid_value=20261217),
                ))
                fresh = stack.enter_context(patch.object(data.DataAPI, 'is_updated', return_value=True))
                for updater in (CoreDataUpdater, SellsideDataUpdater,
                                RiskModelUpdater, CustomDataUpdater):
                    stack.enter_context(patch.object(updater, 'update'))
                stack.enter_context(patch('src.ops.tasks.update_records._UpdateRecords', []))
                stack.enter_context(patch.object(
                    AnnouncementAgent, 'update', return_value=Base.UpdateFlag.FAILED, side_effect=failure,
                ))
                for name in ('SummaryAPI', 'NotificationAPI', 'Proj', 'print_update_records', 'refresh_daily'):
                    stack.enter_context(patch.object(update, name))
                factors = stack.enter_context(patch.object(update, 'FactorAPI'))
                models = stack.enter_context(patch.object(update, 'ModelAPI'))
                trading = stack.enter_context(patch.object(update, 'TradingAPI'))
                error = stack.enter_context(patch.object(data.Logger, 'error'))
                conclusion = stack.enter_context(patch.object(data.Logger, 'conclude'))
                traceback = stack.enter_context(patch.object(data.Logger, 'print_exc'))

                update.UpdateAPI.daily()

                expected = str(failure) if failure else 'Announcement update incomplete'
                error.assert_called_once()
                self.assertIn(expected, error.call_args.args[0])
                conclusion.assert_called_once_with(error.call_args.args[0], level='warning')
                if failure is None:
                    traceback.assert_not_called()
                else:
                    traceback.assert_called_once_with(failure)
                fresh.assert_called_once_with()
                factors.update_market_factors.assert_called_once()
                models.update.assert_called_once_with()
                trading.update.assert_called_once_with()

    def test_core_update_exception_still_propagates(self):
        with (patch.object(CoreDataUpdater, 'update', side_effect=RuntimeError('core failed')),
              patch.object(AnnouncementAgent, 'update') as announcement,
              patch('src.ops.tasks.update_records._UpdateRecords', [])):
            with self.assertRaisesRegex(RuntimeError, 'core failed'):
                data.DataAPI.update()
        announcement.assert_not_called()
