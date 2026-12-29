"""Exercise announcement retries and publication without contacting exchanges."""
from __future__ import annotations

import asyncio
import json
import subprocess
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, PropertyMock, call, patch

from src.api.pkgs import data, update
from src.data.crawler.announcement.agent import AnnouncementAgent
from src.data.crawler.announcement.async_race import AsyncProxyRaceExecutor
from src.data.crawler.announcement import async_fetcher, retry_worker
from src.data.crawler.announcement.const import BJTZ, ExchangeType
from src.data.crawler.announcement.recovery import (
    DailyRecovery, Partition, announcement_lock, current_recovery, daily_recovery,
)
from src.ops import announcement_recovery as launcher
from src.data.crawler.announcement.fetcher_task import FetcherTask
from src.data.crawler.announcement.util import Announcement, AnnouncementExporter
from src.data.update.updater import CoreDataUpdater, SellsideDataUpdater
from src.api.pkgs.custom import CustomDataUpdater
from src.proj import Base, CALENDAR, Logger, MACHINE, PATH
from src.proj.util.web.proxy.core import ProxySet, ProxyStats, ProxyStatsSet
from src.proj.util.web.proxy.ppool import AsyncAdaptiveProxyPool, ProxyCache, ProxyFinder, ProxyVerifier, WorkingProxies
from src.res.risk.api import RiskModelUpdater

__all__ = []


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
        recovery = DailyRecovery()
        sse = task('sse', 20261213, [])
        with patch.object(FetcherTask, 'tasks_flat', return_value=[bse, sse]), patch.object(
            AnnouncementAgent, 'get_async_proxy_pool', return_value=pool,
        ):
            flag = await AnnouncementAgent._run_with_proxy_async(20261213, 20261213, workers=1, recovery=recovery)
        self.assertEqual(recovery.pending, {bse.title: bse})
        self.assertEqual(flag, Base.UpdateFlag.FAILED)
        bse.persist_payload.assert_not_called()
        sse.persist_payload.assert_called_once_with([])
        self.assertEqual(pool.refresh_exhausted_url.await_args_list, [call('bse', force=True)] * 3)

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
        self.assertEqual(pool.refresh_exhausted_url.await_args_list, [call('sse', force=True)] * 3)

    async def test_transient_refresh_error_does_not_prevent_the_next_round(self):
        pool = self.pool()
        bse = task('bse', 20261213, [])

        def redistribute(url, *, force):
            if pool.refresh_exhausted_url.await_count == 1:
                raise OSError('temporary discovery failure')
            pool.proxies[url].valid_count = 1

        pool.refresh_exhausted_url.side_effect = redistribute
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool))
        result = await executor.run_exchange_tasks([cast(FetcherTask, bse)], workers=1)

        self.assertTrue(result['ok'])
        self.assertEqual(pool.refresh_exhausted_url.await_args_list, [call('bse', force=True)] * 2)
        bse.fetch_payload_async.assert_awaited_once()

    async def test_exhausted_exchange_refreshes_once_then_resumes(self):
        pool = self.pool()
        bse = task('bse', 20261213, [])

        def redistribute(url, *, force):
            self.assertTrue(force)
            pool.proxies[url].valid_count = 1

        pool.refresh_exhausted_url.side_effect = redistribute
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool))
        result = await asyncio.wait_for(executor.run_exchange_tasks([cast(FetcherTask, bse)], workers=1), 2)
        self.assertTrue(result['ok'])
        self.assertEqual(bse.fetch_payload_async.await_count, 1)
        pool.refresh_exhausted_url.assert_awaited_once_with('bse', force=True)

    async def test_repeated_request_error_has_a_finite_attempt_limit(self):
        pool = self.pool()
        sse = task('sse', 20261213, TimeoutError('first'), TimeoutError('second'))
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool), max_replicas_per_task=1,
                                          max_refresh_rounds=0)
        result = await asyncio.wait_for(executor.run_exchange_tasks([cast(FetcherTask, sse)]), 2)
        self.assertFalse(result['ok'])
        self.assertEqual(result['results'], {})
        self.assertIn('attempt limit reached', str(result['errors'][sse.title]))
        self.assertEqual(str(result['errors'][sse.title].__cause__), 'second')
        pool.refresh_exhausted_url.assert_not_awaited()

    async def test_each_refreshed_round_gets_a_retry_budget(self):
        pool = self.pool()
        sse = task('sse', 20261213, *[TimeoutError()] * 7, [])
        executor = AsyncProxyRaceExecutor(cast(AsyncAdaptiveProxyPool, pool), max_replicas_per_task=1)

        result = await executor.run_exchange_tasks([cast(FetcherTask, sse)], workers=1)

        self.assertTrue(result['ok'])
        self.assertEqual(pool.refresh_exhausted_url.await_args_list, [call('sse', force=True)] * 3)
        self.assertEqual(sse.fetch_payload_async.await_count, 8)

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
    def test_sync_download_requires_success_from_every_partition(self):
        with (TemporaryDirectory() as tmp, patch.object(PATH, 'runtime', Path(tmp)),
              patch.object(AnnouncementAgent, 'get_proxy_caller_list') as prepare):
            callers = prepare.return_value
            callers.__len__.return_value = 2
            for results, expected in [([True, True], Base.UpdateFlag.SUCCESS),
                                      ([True, False], Base.UpdateFlag.FAILED),
                                      ([TimeoutError(), True], Base.UpdateFlag.FAILED),
                                      ([True], Base.UpdateFlag.FAILED)]:
                with self.subTest(results=results):
                    callers.execute_with_partition.return_value = results
                    self.assertEqual(AnnouncementAgent.run_with_proxy(20261218, 20261218), expected)

    def test_wrong_exchange_or_date_never_creates_an_empty_partition(self):
        row = Announcement.from_bse({'companyCd': '920001', 'publishDate': '2026-12-18'})
        with patch.object(AnnouncementExporter, 'export_path') as output:
            for exchange, date in [('sse', 20261218), ('bse', 20261219)]:
                with self.assertRaises(ValueError):
                    AnnouncementExporter(exchange).save_data([row], date, date)
            output.assert_not_called()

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

    def test_daily_launches_recovery_even_when_pool_initialization_raises(self):
        task = FetcherTask(ExchangeType.BSE, 20261218, 20261218)
        with ExitStack() as stack:
            stack.enter_context(patch.object(update, 'MACHINE', SimpleNamespace(updatable=True)))
            stack.enter_context(patch.object(CALENDAR, 'update_to', return_value=20261218))
            stack.enter_context(patch.object(update.DiskTTLCache, 'get', return_value=SimpleNamespace(valid_value=20261218)))
            for updater in (CoreDataUpdater, SellsideDataUpdater, RiskModelUpdater, CustomDataUpdater):
                stack.enter_context(patch.object(updater, 'update'))
            stack.enter_context(patch('src.ops.tasks.update_records._UpdateRecords', []))
            stack.enter_context(patch.object(FetcherTask, 'tasks_flat', return_value=[task]))
            stack.enter_context(patch.object(AnnouncementAgent, 'get_async_proxy_pool', side_effect=TimeoutError()))
            stack.enter_context(patch.object(Logger, 'print_exc'))
            stack.enter_context(patch.object(PATH, 'runtime', Path(stack.enter_context(TemporaryDirectory()))))
            spawn = stack.enter_context(patch.object(subprocess, 'Popen'))
            conclusion = stack.enter_context(patch.object(Logger, 'conclude'))

            def downstream():
                spawn.assert_called_once()
                spawn.return_value.wait.assert_not_called()
                conclusion.assert_not_called()
                folder = Path(spawn.call_args.args[0][-1])
                (folder / 'result.json').write_text(json.dumps({'ok': False, 'summary': 'bse failed'}))

            step = stack.enter_context(patch.object(update.UpdateAPI, '_after_data_update', side_effect=downstream))
            update.UpdateAPI.daily()
            step.assert_called_once()
            conclusion.assert_called_once_with('bse failed', level='warning')

    def test_core_update_exception_still_propagates(self):
        with (patch.object(CoreDataUpdater, 'update', side_effect=RuntimeError('core failed')),
              patch.object(AnnouncementAgent, 'update') as announcement,
              patch('src.ops.tasks.update_records._UpdateRecords', [])):
            with self.assertRaisesRegex(RuntimeError, 'core failed'):
                data.DataAPI.update()
        announcement.assert_not_called()


class SerialRetryTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.job = Partition(exchange='bse', date=20261218, proxies=['first', 'second'])
        self.discovery = self.enterContext(patch.object(retry_worker, '_discover', return_value=[]))

    async def test_serial_proxy_then_direct_and_skip_completed_partition(self):
        jobs = [self.job, Partition(exchange='sse', date=20261218, proxies=[])]
        with (TemporaryDirectory() as directory, patch.object(CALENDAR, 'update_to', return_value=20261218),
              patch.object(CALENDAR, 'now', return_value=datetime(2026, 12, 21, 18, tzinfo=BJTZ)),
              patch.object(AnnouncementExporter, 'export_path', autospec=True,
                           side_effect=lambda exporter, day: Path(directory) / f'{exporter.exchange}.{day}.feather'),
              patch.object(FetcherTask, 'fetch_date_async', side_effect=[TimeoutError(), ValueError(), []]) as fetch):
            AnnouncementExporter('sse').save_data([], 20261218, 20261218)
            result = await retry_worker._run(jobs)
            self.assertTrue((Path(directory) / 'bse.20261218.feather').exists())
        self.assertTrue(result['ok'])
        self.assertIn('bse/20261218=direct', str(result['summary']))
        self.assertIn('sse/20261218=existing', str(result['summary']))
        self.assertEqual(fetch.await_args_list, [call('first'), call('second'), call(None)])

    async def test_full_configured_list_is_tried_before_direct(self):
        self.job['proxies'] = [f'proxy{i}' for i in range(7)]
        with (patch.object(retry_worker, 'serial_proxy_limit', return_value=7),
              patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
              patch.object(FetcherTask, 'fetch_date_async', side_effect=TimeoutError()) as fetch):
            await retry_worker._run([self.job])
        self.assertEqual(fetch.await_args_list, [call(proxy) for proxy in self.job['proxies']] + [call(None)])

    async def test_per_exchange_discovery_is_followed_by_fetch_before_any_direct_attempt(self):
        events = []

        async def discover(exchange, _attempted):
            events.append(('discover', exchange))
            return [f'{exchange}-fresh']

        async def fetch(task, proxy):
            events.append(('fetch', task.exchange.value, proxy))
            if proxy is not None:
                raise TimeoutError()
            return []

        self.discovery.side_effect = discover
        jobs = [Partition(exchange='bse', date=20261218, proxies=[]),
                Partition(exchange='szse', date=20261218, proxies=[])]
        with (patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
              patch.object(FetcherTask, 'fetch_date_async', autospec=True, side_effect=fetch),
              patch.object(AnnouncementExporter, 'save_data')):
            await retry_worker._run(jobs)
        self.assertEqual(events, [('discover', 'bse'), ('fetch', 'bse', 'bse-fresh'),
                                  ('discover', 'szse'), ('fetch', 'szse', 'szse-fresh'),
                                  ('fetch', 'bse', None), ('fetch', 'szse', None)])

    async def test_proxy_success_does_not_open_a_direct_connection(self):
        with (patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock,
                           side_effect=[False, True]),
              patch.object(FetcherTask, 'fetch_date_async', return_value=[]) as fetch,
              patch.object(AnnouncementExporter, 'save_data')):
            result = await retry_worker._run([self.job])
        self.assertTrue(result['ok'])
        self.assertIn('=proxy', str(result['summary']))
        fetch.assert_awaited_once_with('first')

    async def test_failures_do_not_stop_later_days_or_publish_failed_attempts(self):
        later = Partition(exchange='bse', date=20261217, proxies=[])
        with (patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
              patch.object(FetcherTask, 'fetch_date_async', side_effect=TimeoutError('private URL')) as fetch,
              patch.object(AnnouncementExporter, 'save_data') as save):
            result = await retry_worker._run([self.job, later])
        self.assertFalse(result['ok'])
        self.assertEqual(fetch.await_args_list, [call('first'), call('second'), call(None), call(None)])
        self.assertIn('bse/20261217=TimeoutError', str(result['summary']))
        self.assertNotIn('private URL', str(result['summary']))
        save.assert_not_called()

    async def test_missing_file_after_save_is_not_a_success(self):
        with (patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
              patch.object(FetcherTask, 'fetch_date_async', return_value=[]),
              patch.object(AnnouncementExporter, 'save_data') as save):
            result = await retry_worker._run([self.job])
        save.assert_called_once_with([], 20261218, 20261218, missing_only=True)
        self.assertFalse(result['ok'])
        self.assertIn('write failed', str(result['summary']))

    async def test_write_error_does_not_trigger_more_downloads(self):
        with (patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
              patch.object(FetcherTask, 'fetch_date_async', return_value=[]) as fetch,
              patch.object(AnnouncementExporter, 'save_data', side_effect=PermissionError)):
            result = await retry_worker._run([self.job])
        fetch.assert_awaited_once_with('first')
        self.discovery.assert_not_awaited()
        self.assertFalse(result['ok'])
        self.assertIn('write failed', str(result['summary']))

    async def test_per_attempt_timeout_preserves_all_later_attempts(self):
        async def hang(proxy):
            await asyncio.Event().wait()

        with (patch.object(retry_worker, '_PROXY_SECONDS', .01),
              patch.object(retry_worker, '_DIRECT_SECONDS', .01),
              patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
              patch.object(FetcherTask, 'fetch_date_async', side_effect=hang) as fetch):
            result = await retry_worker._run([self.job, Partition(exchange='szse', date=20261217, proxies=[])])
        self.assertEqual(fetch.await_args_list, [call('first'), call('second'), call(None), call(None)])
        self.assertFalse(result['ok'])
        self.assertEqual(str(result['summary']).count('=TimeoutError'), 2)

    async def test_sse_and_szse_distinguish_missing_pages_from_empty_days(self):
        sse = async_fetcher.AsyncSSEAnnFetcher()
        szse = async_fetcher.AsyncSZSEAnnFetcher()
        with (patch.object(sse, 'session', Mock()), patch.object(szse, 'session', Mock()),
              patch.object(async_fetcher, 'request_with_timeouterror_async') as request):
            request.return_value = SimpleNamespace(text='jsonp({"pageHelp":{"pageCount":0,"data":[]}})')
            self.assertEqual(await sse.fetch_announcements(20261218, 20261218), [])
            for count, content in [(2, []), (-1, []), (1, [[]])]:
                request.return_value = SimpleNamespace(
                    text='jsonp(' + json.dumps({'pageHelp': {'pageCount': count, 'data': content}}) + ')')
                with self.assertRaises(ValueError):
                    await sse.fetch_announcements(20261218, 20261218)
            request.return_value = Mock()
            request.return_value.json.return_value = dict(announceCount=0, data=[])
            self.assertEqual(await szse.fetch_announcements(20261218, 20261218), [])
            request.return_value.json.return_value = dict(announceCount=1, data=[])
            with self.assertRaises(ValueError):
                await szse.fetch_announcements(20261218, 20261218)

    async def test_bse_requires_pagination_but_accepts_explicit_empty_day(self):
        fetcher = async_fetcher.AsyncBSEAnnFetcher()
        session = Mock()
        session.get = AsyncMock(return_value=Mock())
        with (patch.object(fetcher, 'session', session),
              patch.object(async_fetcher, 'request_with_timeouterror_async') as request):
            for response in ('jsonp([])', 'jsonp([{}])', 'jsonp([{"listInfo":{"totalPages":2,"content":[]}}])',
                             'jsonp([{"listInfo":{"totalPages":0,"totalElements":1,"content":[]}}])'):
                request.return_value = SimpleNamespace(text=response)
                with self.assertRaises(ValueError):
                    await fetcher.fetch_announcements(20261218, 20261218)
            request.return_value = SimpleNamespace(text='jsonp([{"listInfo":{"totalPages":0,"content":[]}}])')
            self.assertEqual(await fetcher.fetch_announcements(20261218, 20261218), [])
            request.side_effect = [
                SimpleNamespace(text='jsonp(' + json.dumps([{'listInfo': {'totalPages': 2, 'content': [
                    {'companyCd': code, 'publishDate': '2026-12-18', 'disclosureTitle': 'report'},
                ]}}]) + ')') for code in ('920001', '920002')
            ]
            rows = await fetcher.fetch_announcements(20261218, 20261218)
            self.assertEqual([row.secid for row in rows], [920001, 920002])
            request.side_effect = [
                SimpleNamespace(text='jsonp(' + json.dumps([{'listInfo': {'totalPages': pages, 'content': [
                    {'companyCd': '920001', 'publishDate': '2026-12-18'},
                ]}}]) + ')') for pages in (3, 2)
            ]
            with self.assertRaisesRegex(ValueError, 'Incomplete BSE'):
                await fetcher.fetch_announcements(20261218, 20261218)


class RecoveryProcessTest(TestCase):
    def test_service_handoff_does_not_wait_for_the_download(self):
        with (TemporaryDirectory() as temp, patch.object(PATH, 'runtime', Path(temp)),
              patch.dict(os.environ, {'INVOCATION_ID': 'unit', 'LEARNDL_MANAGED_RUN': 'daily',
                                      'XDG_RUNTIME_DIR': temp, 'LEARNDL_LOCK_FD': '7'}),
              patch('sys.platform', 'linux'), patch.object(subprocess, 'Popen') as spawn,
              patch.object(Logger, 'conclude') as conclusion):
            recovery = DailyRecovery()
            recovery.pending['job'] = FetcherTask(ExchangeType.BSE, 20261218, 20261218)
            self.assertTrue(recovery.start())
            assert recovery.unit and recovery.directory
            self.assertIn('--dispatch', spawn.call_args.args[0])
            self.assertNotIn('LEARNDL_LOCK_FD', spawn.call_args.kwargs['env'])
            with patch.object(subprocess, 'run') as run:
                launcher._dispatch(recovery.directory, recovery.unit)
                args = run.call_args.args[0]
                self.assertIn('--user', args)
                self.assertNotIn('--wait', args)
                self.assertIn('--managed', args)
            spawn.return_value.poll.return_value = 0
            recovery.finish()
            self.assertIn(recovery.unit, conclusion.call_args.args[0])
            self.assertTrue((recovery.directory / 'jobs.json').exists())

    def test_dispatch_timeout_cannot_replace_an_already_claimed_result(self):
        with (TemporaryDirectory() as temp, patch.object(PATH, 'runtime', Path(temp)),
              patch('sys.argv', ['launcher', '--dispatch', 'unit', temp]),
              patch.object(launcher, '_dispatch', side_effect=TimeoutError)):
            folder = Path(temp)
            (folder / 'jobs.json').write_text('[]')
            retry_worker._main(folder)
            launcher._main()
            self.assertTrue(json.loads((folder / 'result.json').read_text())['ok'])
            (folder / 'result.json').unlink()
            (folder / 'jobs.json').write_text('[]')
            with self.assertRaises(SystemExit):
                launcher._main()
            retry_worker._main(folder)
            self.assertIn('launch failed', json.loads((folder / 'result.json').read_text())['summary'])

    def test_competing_manual_and_background_downloads_are_excluded(self):
        with (TemporaryDirectory() as temp, patch.object(PATH, 'runtime', Path(temp)),
              patch.object(FetcherTask, 'tasks_flat', return_value=[]) as plan,
              patch.object(retry_worker, '_recover') as download):
            folder = Path(temp)
            (folder / 'jobs.json').write_text('[{}]')
            with announcement_lock():
                for run in (AnnouncementAgent.run_with_proxy_async, AnnouncementAgent.run_with_proxy):
                    self.assertEqual(run(20261218, 20261218), Base.UpdateFlag.FAILED)
                retry_worker._main(folder)
                self.assertFalse(json.loads((folder / 'result.json').read_text())['ok'])
                plan.assert_not_called()
                download.assert_not_called()
            self.assertEqual(AnnouncementAgent.run_with_proxy_async(20261218, 20261218), Base.UpdateFlag.SKIPPED)

    def test_parent_freezes_proxy_limit_for_each_partition(self):
        task = FetcherTask(ExchangeType.BSE, 20261218, 20261218)
        candidates = [SimpleNamespace(valid=True, stats={'error': i}, url=f'p{i}') for i in reversed(range(7))]
        for configured, expected in [(5, 5), (2, 2), (0, 0), (12, 7), (-1, 5), (True, 5)]:
            with (self.subTest(configured=configured), TemporaryDirectory() as temp,
                  patch.object(PATH, 'runtime', Path(temp)), patch.object(subprocess, 'Popen') as spawn,
                  patch.object(MACHINE, 'preference', return_value=configured), patch.object(Logger, 'conclude'),
                  patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False),
                  daily_recovery()):
                active = current_recovery.get()
                assert active is not None
                active.pending[task.title] = task
                active.pool = Mock(proxies={task.url: candidates})
                self.assertTrue(active.start())
                directory = Path(spawn.call_args.args[0][-1])
                jobs = json.loads((directory / 'jobs.json').read_text())
                self.assertEqual(jobs[0]['proxies'], [f'p{i}' for i in range(expected)])

    def test_single_child_result_and_clean_proxy_environment(self):
        task = FetcherTask(ExchangeType.BSE, 20261218, 20261218)
        with (TemporaryDirectory() as temp, patch.object(PATH, 'runtime', Path(temp)),
              patch.dict(os.environ, {'HTTPS_PROXY': 'external', 'all_proxy': 'external'}),
              patch.object(subprocess, 'Popen') as spawn, patch.object(Logger, 'conclude') as conclusion):
            with daily_recovery():
                active = current_recovery.get()
                assert active is not None
                self.assertFalse(active.start())
                spawn.assert_not_called()
                active.pending[task.title] = task
                self.assertTrue(active.start())
                spawn.assert_called_once()
                env = spawn.call_args.kwargs['env']
                self.assertNotIn('HTTPS_PROXY', env)
                self.assertNotIn('all_proxy', env)
                directory = Path(spawn.call_args.args[0][-1])
                self.assertEqual(json.loads((directory / 'jobs.json').read_text()),
                                 [dict(exchange='bse', date=20261218, proxies=[])])
                (directory / 'result.json').write_text(json.dumps({'ok': True, 'summary': 'recovered'}))
                spawn.return_value.wait.assert_not_called()
                conclusion.assert_not_called()
            conclusion.assert_called_once_with('recovered', level='info')
            self.assertFalse(directory.exists())
            self.assertIsNone(current_recovery.get())

    def test_normal_daily_exit_leaves_late_failure_receipt_outside_daily_session(self):
        task = FetcherTask(ExchangeType.BSE, 20261218, 20261218)
        with (TemporaryDirectory() as temp, patch.object(PATH, 'runtime', Path(temp)),
              patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': 'daily'}),
              patch.object(subprocess, 'Popen') as spawn, patch.object(Logger, 'conclude') as conclusion):
            child = spawn.return_value
            child.poll.return_value = None
            with daily_recovery():
                active = current_recovery.get()
                assert active is not None
                active.pending[task.title] = task
                self.assertTrue(active.start())
            self.assertTrue(spawn.call_args.kwargs['start_new_session'])
            self.assertNotIn('LEARNDL_MANAGED_RUN', spawn.call_args.kwargs['env'])
            self.assertIn('--managed', spawn.call_args.args[0])
            child.wait.assert_not_called()
            child.terminate.assert_not_called()
            child.kill.assert_not_called()
            folder = Path(spawn.call_args.args[0][-1])
            self.assertIn('still running', conclusion.call_args.args[0])
            with patch.object(retry_worker, '_recover', side_effect=TimeoutError):
                retry_worker._main(folder)
            report = json.loads((folder / 'result.json').read_text())
            self.assertFalse(report['ok'])
            self.assertIn('bse/20261218=TimeoutError', report['summary'])
            self.assertFalse((folder / 'jobs.json').exists())
            conclusion.assert_called_once()

    def test_early_parent_exit_preserves_worker_and_original_exception(self):
        task = FetcherTask(ExchangeType.BSE, 20261218, 20261218)
        with (TemporaryDirectory() as temp, patch.object(PATH, 'runtime', Path(temp)),
              patch.object(subprocess, 'Popen') as spawn, patch.object(Logger, 'conclude') as conclusion,
              patch.object(FetcherTask, 'should_be_skipped', new_callable=PropertyMock, return_value=False)):
            child = spawn.return_value
            child.poll.return_value = None
            child.pid = 1234
            with self.assertRaisesRegex(RuntimeError, 'model failure'), daily_recovery():
                active = current_recovery.get()
                assert active is not None
                active.pending[task.title] = task
                self.assertTrue(active.start())
                raise RuntimeError('model failure')
            child.terminate.assert_not_called()
            child.kill.assert_not_called()
            child.wait.assert_not_called()
            conclusion.assert_called_once()
            self.assertIn('still running (PID 1234', conclusion.call_args.args[0])
            self.assertEqual(conclusion.call_args.kwargs['level'], 'info')
            folder = Path(spawn.call_args.args[0][-1])
            self.assertIn(str(folder / 'result.json'), conclusion.call_args.args[0])
            with patch.object(retry_worker, '_recover', return_value='direct') as recover:
                retry_worker._main(folder)
            recover.assert_awaited_once()
            self.assertFalse((folder / 'jobs.json').exists())
            self.assertTrue(json.loads((folder / 'result.json').read_text())['ok'])
            conclusion.assert_called_once()
