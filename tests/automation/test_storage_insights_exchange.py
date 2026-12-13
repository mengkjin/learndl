"""Static storage report publication uses isolated shares and no email."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import runpy
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.automation.artifact_exchange.storage_insights import (
    ReportCatalog, daily_storage_reports, metadata, publish_daily, refresh_daily_safe,
)
from src.proj.util.filesys.storage_report import scan_storage, render_html


class StorageInsightsExchangeTest(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / 'project'
        self.root.mkdir()
        (self.root / 'data.txt').write_text('test')
        self.config = SimpleNamespace(enabled=True, role='publisher', shared_root=self.base / 'share',
                                      state=self.base / 'private', source_host='server')
        self.now = datetime.now(timezone.utc)
        self.target = self.base / 'share/persistent/storage_insights/server/latest.html'
        self.addCleanup(patch.stopall)
        patch('src.automation.artifact_exchange.storage_insights.sandboxed', return_value=False).start()

    def publish(self, now=None):
        return publish_daily(self.root, 0, config=self.config, now=now or self.now)

    def test_daily_dedup_replace_and_static_only(self):
        self.assertEqual(self.publish(), 'published')
        before = self.target.read_bytes()
        stamp = self.target.stat().st_mtime_ns
        with patch('src.proj.util.filesys.storage_report.scan_storage', side_effect=AssertionError('Duplicate scan')):
            self.assertEqual(self.publish(), 'already published')
        self.assertEqual(self.target.stat().st_mtime_ns, stamp)
        self.assertEqual(self.publish(self.now + timedelta(days=1)), 'published')
        self.assertNotEqual(self.target.read_bytes(), before)
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])
        self.assertEqual(list(self.base.rglob('*.sqlite3')), [])

    def test_each_daily_run_keeps_one_matching_local_and_synced_report(self):
        folder = daily_storage_reports(self.root)
        ids = []
        with patch('src.automation.artifact_exchange.storage_insights.Config.load', return_value=self.config), \
                patch('src.proj.util.filesys.storage_report.scan_storage', wraps=scan_storage) as scans:
            for _ in range(3):
                refresh_daily_safe(self.root)
                report = max(folder.glob('*.html'))
                info = metadata(report.read_text())
                with closing(sqlite3.connect(report.with_suffix('.sqlite3'))) as index:
                    index_id = index.execute("SELECT value FROM metadata WHERE key='report_id'").fetchone()[0]
                self.assertEqual(index_id, info['report_id'])
                self.assertEqual(metadata(self.target.read_text())['report_id'], index_id)
                ids.append(index_id)
            self.assertEqual(scans.call_count, 3)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(len(list(folder.glob('*.html'))), 2)
        self.assertEqual(len(list(folder.glob('*.sqlite3'))), 2)
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_non_publisher_daily_run_still_updates_local_report(self):
        self.config.role = 'receiver'
        with patch('src.automation.artifact_exchange.storage_insights.Config.load', return_value=self.config):
            refresh_daily_safe(self.root)
        self.assertEqual(len(list(daily_storage_reports(self.root).glob('*.html'))), 1)
        self.assertFalse(self.target.exists())

    def test_daily_scan_logs_only_start_and_finish_with_duration(self):
        from src.proj import Logger

        with (patch('src.automation.artifact_exchange.storage_insights.Config.load', return_value=self.config),
              patch.object(Logger, 'divider') as timing,
              patch.object(Logger, 'stdout') as progress):
            refresh_daily_safe(self.root)

        self.assertEqual(timing.call_count, 2)
        self.assertRegex(timing.call_args_list[0].kwargs['msg'], r'^Storage Insights Scan Start at \d{4}-\d{2}-\d{2}')
        self.assertRegex(timing.call_args_list[1].kwargs['msg'], r'^Storage Insights Scan Finish at \d{4}-\d{2}-\d{2}.*Cost ')
        progress.assert_not_called()
        self.assertTrue(self.target.is_file())

    def test_late_publication_does_not_replace_a_newer_scan(self):
        older = scan_storage(self.root)
        older.finished = (self.now - timedelta(minutes=1)).isoformat()
        newer = scan_storage(self.root)
        newer.finished = self.now.isoformat()
        older_path = self.base / 'older.html'
        newer_path = self.base / 'newer.html'
        older_path.write_text(render_html(older))
        newer_path.write_text(render_html(newer))
        self.assertEqual(publish_daily(self.root, 0, config=self.config, force=True, report=newer_path), 'published')
        outcome = publish_daily(self.root, 0, config=self.config, force=True, report=older_path)
        self.assertEqual(outcome, 'newer report already published')
        self.assertEqual(metadata(self.target.read_text())['report_id'], newer.report_id)

    def test_local_scan_failure_preserves_last_good_pair_and_synced_report(self):
        from src.proj import Logger

        with patch('src.automation.artifact_exchange.storage_insights.Config.load', return_value=self.config):
            refresh_daily_safe(self.root)
            before = self.target.read_bytes()
            folder = daily_storage_reports(self.root)
            good = set(folder.iterdir())
            with patch('src.proj.util.filesys.storage_report.generate_report', side_effect=sqlite3.OperationalError('full')), \
                    patch.object(Logger, 'error') as log:
                refresh_daily_safe(self.root)
            log.assert_called_once()
            self.assertEqual(set(folder.iterdir()), good)
            self.assertEqual(self.target.read_bytes(), before)

    def test_failure_preserves_last_report_then_retries(self):
        self.publish()
        before = self.target.read_bytes()
        tomorrow = self.now + timedelta(days=1)
        with patch('src.proj.util.filesys.storage_report.scan_storage', side_effect=OSError('scan failed')):
            with self.assertRaises(OSError):
                self.publish(tomorrow)
        self.assertEqual(self.target.read_bytes(), before)
        original = os.replace
        def fail_replace(path, destination):
            if Path(destination) == self.target:
                raise OSError('publish interrupted')
            return original(path, destination)
        with patch('src.shared.file_ops.os.replace', fail_replace):
            with self.assertRaises(OSError):
                self.publish(tomorrow)
        self.assertEqual(self.target.read_bytes(), before)
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])
        self.assertEqual(self.publish(tomorrow), 'published')

    def test_reuses_sufficiently_recent_manual_report(self):
        from src.proj.env.path import storage_reports
        scan = scan_storage(self.root)
        folder = storage_reports(self.root)
        folder.mkdir(parents=True)
        (folder / 'manual.html').write_text(render_html(scan))
        with patch('src.proj.util.filesys.storage_report.scan_storage', side_effect=AssertionError('Repeated scan')):
            self.assertEqual(self.publish(), 'published')
        self.assertEqual(metadata(self.target.read_text())['report_id'], scan.report_id)

    def test_multiple_hosts_cached_and_partial_reports(self):
        scan = scan_storage(self.root)
        scan.node.complete = False
        scan.error_count = 1
        with patch('src.proj.util.filesys.storage_report.scan_storage', return_value=scan):
            self.publish()
        self.config.source_host = 'second'
        self.publish()
        catalog = ReportCatalog(self.config.shared_root)
        entries = catalog.refresh()
        self.assertEqual({report['source_host'] for report in entries}, {'server', 'second'})
        self.assertFalse(next(report for report in entries if report['source_host'] == 'server')['complete'])
        with patch.object(Path, 'read_text', side_effect=AssertionError('Unchanged report read again')):
            self.assertEqual(catalog.refresh(), entries)
        self.assertEqual(metadata(catalog.entries['server']['content'])['root'], str(self.root.resolve()))
        self.target.write_text('<script id="storage-metadata" type="application/json">[]</script></html>')
        self.assertEqual(catalog.refresh(), entries)

    def test_receiver_and_autofix_skip(self):
        self.config.role = 'receiver'
        self.assertEqual(self.publish(), 'disabled')
        self.config.role = 'publisher'
        with patch('src.automation.artifact_exchange.storage_insights.sandboxed', return_value=True):
            self.assertEqual(self.publish(), 'disabled')
        self.assertFalse(self.target.exists())

    def test_concurrent_requests_scan_once(self):
        import threading
        entered, release = threading.Event(), threading.Event()
        actual = scan_storage
        results = []
        def slow_scan(root):
            entered.set()
            if not release.wait(5):
                raise RuntimeError('Test timed out')
            return actual(root)
        with patch('src.proj.util.filesys.storage_report.scan_storage', side_effect=slow_scan) as scanner:
            worker = threading.Thread(target=lambda: results.append(self.publish()))
            worker.start()
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.publish(), 'publication in progress')
            finally:
                release.set()
                worker.join(5)
            self.assertEqual(results, ['published'])
            self.assertEqual(scanner.call_count, 1)

    def test_manual_report_before_update_completion_requires_fresh_scan(self):
        from src.proj.env.path import storage_reports
        scan = scan_storage(self.root)
        folder = storage_reports(self.root)
        folder.mkdir(parents=True)
        (folder / 'older.html').write_text(render_html(scan))
        completed = datetime.fromisoformat(scan.finished).timestamp() + 1
        publish_daily(self.root, completed, config=self.config, now=self.now)
        self.assertNotEqual(metadata(self.target.read_text())['report_id'], scan.report_id)

    def test_daily_hook_skips_incomplete_update_and_report_failure_is_contained(self):
        from src.api.pkgs.data import DataAPI
        from src.api.pkgs.update import UpdateAPI
        from src.automation.artifact_exchange import production, storage_insights
        from src.automation.scheduling.config import resolve_entrypoint
        from src.proj import Logger, MACHINE, PATH
        from src.proj.util.filesys.shared_sync import SharedSync

        main = runpy.run_path(str(resolve_entrypoint('daily_update')))['main']
        # Keep the script wrapper while bypassing admission, task recording and mail.
        with (patch('src.proj.util.functional.parallel.is_main_process', return_value=False),
              patch.object(SharedSync, 'sync') as shared_sync,
              patch.object(UpdateAPI, 'daily') as daily,
              patch.object(DataAPI, 'is_updated', return_value=False) as updated,
              patch.object(MACHINE, 'updatable', True),
              patch.object(PATH, 'production', self.root),
              patch.object(production, 'sync_current_safe') as production_sync,
              patch.object(storage_insights, 'publish_daily', side_effect=OSError('failed')) as publish,
              patch.object(Logger, 'error') as error):
            self.assertEqual(main().outcome, 'success')
            production_sync.assert_not_called()
            publish.assert_not_called()
            error.assert_not_called()
            updated.return_value = True
            self.assertEqual(main().outcome, 'success')
            production_sync.assert_called_once_with()
            self.assertEqual(publish.call_count, 1)
            self.assertEqual(publish.call_args.args[0], self.root.resolve())
            self.assertTrue(publish.call_args.kwargs['force'])
            self.assertEqual(publish.call_args.kwargs['report'].parent, daily_storage_reports(self.root.resolve()))
            error.assert_called_once()
            self.assertEqual(shared_sync.call_count, 2)
            self.assertEqual(daily.call_count, 2)

    def test_forced_manual_report_replaces_today_without_scanning_again(self):
        self.publish()
        previous = metadata(self.target.read_text())['report_id']
        manual = self.base / 'manual.html'
        scan = scan_storage(self.root)
        manual.write_text(render_html(scan))
        with patch('src.proj.util.filesys.storage_report.scan_storage', side_effect=AssertionError('Repeated scan')):
            result = publish_daily(self.root, 0, config=self.config, now=self.now, force=True, report=manual)
        self.assertEqual(result, 'published')
        self.assertEqual(metadata(self.target.read_text())['report_id'], scan.report_id)
        self.assertNotEqual(previous, scan.report_id)
        self.assertEqual(ReportCatalog(self.config.shared_root).refresh()[0]['report_id'], scan.report_id)
        self.assertFalse((self.config.shared_root / 'storage_insights').exists())
