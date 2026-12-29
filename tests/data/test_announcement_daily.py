"""Check scheduled announcement retries, forced freshness and summary reuse offline."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from curl_cffi import CurlOpt

from src.data.crawler.announcement import daily, retry_worker
from src.data.crawler.announcement.agent import AnnouncementAgent
from src.data.crawler.announcement.async_fetcher import AsyncSSEAnnFetcher
from src.data.crawler.announcement.async_race import AsyncProxyRaceExecutor
from src.data.crawler.announcement.const import BJTZ, ExchangeType
from src.data.crawler.announcement.fetcher_task import FetcherTask
from src.data.crawler.announcement.recovery import announcement_lock, current_recovery, daily_recovery
from src.data.crawler.announcement.util import Announcement, AnnouncementExporter
from src.proj import CALENDAR, Logger, MACHINE, PATH

__all__ = []

_DAY = 20261218


class ScheduledAnnouncementsTest(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(PATH, 'lc_machine', root))
        stack.enter_context(patch.object(PATH, 'runtime', root / 'locks'))
        stack.enter_context(patch.object(AnnouncementAgent, 'START_DATE', _DAY))
        stack.enter_context(patch.object(CALENDAR, 'now', return_value=datetime(2026, 12, 18, 19, tzinfo=BJTZ)))
        stack.enter_context(patch.object(CALENDAR, 'update_to', return_value=_DAY))
        stack.enter_context(patch.object(CALENDAR, 'update_from', return_value=_DAY))
        stack.enter_context(patch.object(MACHINE, 'preference', return_value=2))
        stack.enter_context(patch.object(retry_worker, '_discover', return_value=[]))
        stack.enter_context(patch.object(
            AnnouncementExporter, 'export_path', autospec=True,
            side_effect=lambda exporter, day: root / f'{exporter.exchange}.{day}.feather'))
        self.bse = AnnouncementExporter('bse')
        self.row = Announcement.from_bse({'companyCd': '920001', 'publishDate': '2026-12-18',
                                         'disclosureTitle': 'first'})
        self.bse.save_data([self.row], _DAY, _DAY)
        candidates = [SimpleNamespace(valid=True, url=url, stats={'error': i})
                      for i, url in enumerate(('tried', 'second', 'third'))]
        pool = Mock(proxies={ExchangeType.BSE.exchange_url: candidates})
        self.pool = stack.enter_context(patch.object(AnnouncementAgent, 'get_async_proxy_pool', return_value=pool))

        async def first_pass(tasks, *, workers):
            task = tasks[0]
            success = task.exchange != ExchangeType.BSE
            return dict(ok=success, errors={} if success else {task.title: TimeoutError()},
                        results={task.title: []} if success else {}, tried_proxies={task.title: {'tried'}})

        self.first = stack.enter_context(patch.object(AsyncProxyRaceExecutor, 'run_exchange_tasks', side_effect=first_pass))
        self.serial = stack.enter_context(patch.object(FetcherTask, 'fetch_date_async', return_value=[]))

    def test_forced_serial_replaces_fresh_file_and_summary_does_not_download(self):
        before = self.bse.stamp(_DAY)
        second = Announcement.from_bse({'companyCd': '920001', 'publishDate': '2026-12-18',
                                        'disclosureTitle': 'second'})
        self.serial.side_effect = [TimeoutError(), ValueError(), [self.row, second]]
        self.assertTrue(daily.run_scheduled(_DAY))
        self.assertNotEqual(before, self.bse.stamp(_DAY))
        self.assertEqual(self.first.await_count, 3)
        self.assertEqual([x.args[0] for x in self.serial.await_args_list], ['second', 'third', None])
        self.assertEqual(FetcherTask.tasks_flat(_DAY, _DAY), [])
        self.pool.reset_mock()
        with patch.object(Logger, 'info') as info:
            daily.log_summary(_DAY, skipped=True)
        self.pool.assert_not_called()
        messages = ' '.join(call.args[0] for call in info.call_args_list)
        self.assertIn('download skipped', messages)
        self.assertIn('BSE/20261218 | rows=2 | new=1 | route=direct', messages)
        self.assertIn('first-pass failures=1 | serial recovery=1', messages)
        self.assertIn('total stored=2 | missing or stale=0', messages)

    def test_failed_forced_run_does_not_accept_old_file_and_daily_retries_only_gap(self):
        stamp = self.bse.stamp(_DAY)
        self.serial.side_effect = TimeoutError()
        self.assertFalse(daily.run_scheduled(_DAY))
        self.assertEqual(self.bse.stamp(_DAY), stamp)
        self.assertEqual([task.exchange for task in FetcherTask.tasks_flat(_DAY, _DAY)], ['bse'])
        self.bse.save_data([], _DAY, _DAY, missing_only=True)
        self.assertEqual(FetcherTask.tasks_flat(_DAY, _DAY), [])

    def test_verified_empty_days_and_serial_proxy_success(self):
        self.assertTrue(daily.run_scheduled(_DAY))
        self.serial.assert_awaited_once_with('second')
        status = json.loads(self.bse.receipt_path(_DAY).read_text())
        self.assertEqual(status['partitions']['sse']['rows'], 0)
        self.assertEqual(status['partitions']['bse']['route'], 'proxy')
        self.assertEqual(status['partitions']['bse']['added'], 0)

    def test_daily_fallback_reports_its_own_additions(self):
        with daily_recovery(), patch.object(Logger, 'info') as info:
            AnnouncementAgent.update(recovery=current_recovery.get())
            daily.log_summary(_DAY)
        messages = ' '.join(call.args[0] for call in info.call_args_list)
        self.assertIn('SSE/20261218 | rows=0 | new=0 | route=daily parallel', messages)
        self.assertIn('SZSE/20261218 | rows=0 | new=0 | route=daily parallel', messages)

    def test_no_replacement_is_incomplete_even_after_a_reported_success(self):
        with patch.object(AnnouncementExporter, 'save_data'):
            self.assertFalse(daily.run_scheduled(_DAY))
        status = json.loads(self.bse.receipt_path(_DAY).read_text())
        self.assertEqual(set(status['retry']), {'sse', 'szse', 'bse'})

    def test_pool_failure_still_attempts_all_directly(self):
        self.pool.side_effect = TimeoutError()
        self.assertTrue(daily.run_scheduled(_DAY))
        self.assertEqual([x.args[0] for x in self.serial.await_args_list], [None, None, None])

    def test_busy_lock_prevents_both_phases(self):
        with announcement_lock():
            self.assertFalse(daily.run_scheduled(_DAY))
        self.pool.assert_not_called()
        self.serial.assert_not_awaited()

    def test_invalid_receipt_and_missing_partitions_do_not_abort_summary(self):
        path = self.bse.receipt_path(_DAY)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('[]')
        with patch.object(Logger, 'warning') as warning:
            daily.log_summary(_DAY)
        self.assertTrue(warning.called)
        self.pool.assert_not_called()

    def test_corrupt_receipt_cannot_release_an_older_partition(self):
        path = self.bse.receipt_path(_DAY)
        path.parent.mkdir(parents=True, exist_ok=True)
        for data in (b'bad', b'{"day": 20261217, "status": "complete", "retry": {}}',
                     b'{"day": 20261218, "status": "incomplete", "retry": {"bse": "bad"}}'):
            with self.subTest(data=data):
                path.write_bytes(data)
                stamp = self.bse.stamp(_DAY)[-1]
                os.utime(path, ns=(stamp, stamp))
                self.assertFalse(self.bse.should_skip_download(_DAY, _DAY))
                self.bse.save_data([], _DAY, _DAY, missing_only=True)
                self.assertTrue(self.bse.should_skip_download(_DAY, _DAY))

    def test_direct_mode_disables_environment_proxies(self):
        session = Mock(curl_options={})
        with patch('src.data.crawler.announcement.async_fetcher.async_http_session', return_value=session) as create:
            AsyncSSEAnnFetcher().init_session()
        create.assert_called_once_with(proxy=None, trust_env=False)
        self.assertEqual(session.curl_options[CurlOpt.PROXY], '')
