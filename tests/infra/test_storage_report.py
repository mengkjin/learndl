"""Disk reporting checks with temporary data and no real email delivery."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import sqlite3
import threading
import urllib.request
import urllib.error
import json
import socket
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.proj.util.filesys.storage_report import scan_storage, render_html, write_report, generate_report
from src.proj.util.filesys.storage_browser import StorageReportServer
from src.api.cli.computer import ProjectStorageReport

__all__ = []


class StorageReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('stdin', 'stdout'):
            tty = patch(f'sys.{name}.isatty', return_value=False)
            tty.start()
            self.addCleanup(tty.stop)

    def file(self, relative, content=b'x' * 8192):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def nodes(self, node):
        return {node.path: node} | {key: value for child in node.children for key, value in self.nodes(child).items()}

    def test_depths_totals_and_hidden_files(self):
        for path in ('data/DataBase/DB_trade/min/2025/a', 'models/nn/gru/archive/0/a',
                     'data/DataBase/DB_trade/5min/2025/5min.20250102.feather',
                     'data/DataBase/DB_factor/example/2024/example.20240102.feather',
                     'data/DataBase/DB_factor/example/2025',
                     'data/Interim/DataBlock/fit/X_trade.mmap/values.npy',
                     'data/Interim/MiniBatch/runs/active/train/batch.pt',
                     'data/Export/stock_factor/beta/2025/a',
                     'results/trade/backtest/run/a', '.logs/model/operation/year/a',
                     '.local_resources/server/cache/deep/a', 'src/package/deep/a', '.git/objects/a'):
            self.file(path)
        self.file('root-file')
        (self.root / 'empty').mkdir()
        scan = scan_storage(self.root)
        nodes = self.nodes(scan.node)
        for expected in ('data/DataBase/DB_trade/min', 'models/nn/gru',
                         'data/Interim/DataBlock/fit', 'data/Export/stock_factor/beta',
                         'results/trade/backtest', '.logs/model/operation',
                         '.local_resources/server/cache', 'src/package', '.git/objects', 'empty'):
            self.assertIn(expected, nodes)
        self.assertNotIn('models/nn/gru/archive', nodes)
        for path in ('data/DataBase/DB_trade/min/2025', 'data/DataBase/DB_trade/5min/2025',
                     'data/DataBase/DB_factor/example/2024', 'data/Export/stock_factor/beta/2025',
                     'data/Interim/MiniBatch/runs/active', 'data/Interim/DataBlock/fit/X_trade.mmap'):
            self.assertIn(path, nodes)
            self.assertFalse(nodes[path].children)
        self.assertNotIn('data/DataBase/DB_factor/example/2025', nodes)
        expected = self.root.stat().st_blocks * 512 + sum(p.lstat().st_blocks * 512 for p in self.root.rglob('*'))
        self.assertEqual(scan.node.size, expected)
        for node in nodes.values():
            self.assertEqual(node.size, node.own + sum(child.size for child in node.children))

    def test_interim_capacity_and_bind_status_in_snapshot(self):
        from src.proj.util.filesys.storage_mounts import Mount
        from src.proj.util.filesys import storage_report
        self.file('data/Interim/fit.pt')
        self.file('models/weights.pt')
        root = self.root.resolve()
        interim = root / 'data/Interim'
        root_dev = root.stat().st_dev
        other_dev = root_dev + 1000
        mounts = {root: Mount(root_dev, root, '/', '/dev/project', '10'),
                  interim: Mount(other_dev, interim, '/Interim', '/dev/system', '11'),
                  Path('/home'): Mount(other_dev, Path('/home'), '/', '/dev/system', '12')}
        original = Path.lstat

        def lstat(path):
            info = original(path)
            if path.is_relative_to(interim):
                return SimpleNamespace(st_dev=other_dev, st_ino=info.st_ino, st_mode=info.st_mode,
                                       st_nlink=info.st_nlink, st_blocks=info.st_blocks)
            return info

        with patch.object(Path, 'lstat', lstat), patch.object(storage_report, 'linux_mounts', return_value=mounts), \
                patch.object(storage_report, 'expected_interim', return_value=interim):
            scan = scan_storage(root)
        self.assertEqual(scan.interim_warning, '')
        self.assertEqual(scan.filesystems[other_dev].project, self.nodes(scan.node)['data/Interim'].size)
        self.assertEqual(scan.node.size, sum(fs.project for fs in scan.filesystems.values()))
        self.assertIn('<span class="fs-owner">/dev/system · /home</span>', render_html(scan))

        with patch.object(storage_report, 'expected_interim', return_value=root / 'models'), \
                patch.object(storage_report, 'linux_mounts', return_value={}):
            self.assertIn('Expected bind mount missing', render_html(scan_storage(root)))
        with patch.object(storage_report, 'expected_interim', return_value=root / 'models'), \
                patch.object(storage_report, 'linux_mounts', return_value=mounts):
            self.assertEqual(scan_storage(root).interim_warning, 'wrong-source')
        with patch.object(storage_report, 'linux_mounts', side_effect=[mounts, {}]):
            changed = scan_storage(root)
        self.assertFalse(changed.node.complete)
        self.assertEqual(changed.interim_warning, 'changed')

    def test_linux_mount_table_and_fstab_decode_paths(self):
        from src.proj.util.filesys.storage_mounts import expected_interim, linux_mounts
        target = Path('/project space/data/Interim')
        fstab = self.file('fstab', br'/home/cache /project\040space/data/Interim none bind 0 0')
        table = self.file('mountinfo', br'31 24 8:4 /cache /project\040space/data/Interim rw - ext4 /dev/disk rw')
        with patch('sys.platform', 'linux'):
            self.assertEqual(expected_interim(target, fstab), Path('/home/cache'))
            self.assertIsNone(expected_interim(Path('/another/data/Interim'), fstab))
            self.assertEqual(linux_mounts(table)[target].root, '/cache')

    def test_rcquant_year_rows_cover_only_direct_dated_files_and_keep_local_drilldown(self):
        dataset = 'data/Miscellaneous/Rcquant/secmin'
        first = self.file(f'{dataset}/20240229.feather')
        second = self.file(f'{dataset}/20240301.feather')
        os.link(second, self.root / dataset / 'copy.20240302.feather')
        self.file(f'{dataset}/20250102.feather')
        self.file(f'{dataset}/20250230.feather')
        hidden = self.file(f'{dataset}/.pre_backup/20230101.feather')
        os.link(hidden, self.root / dataset / '20230101.feather')
        self.file('data/Miscellaneous/Rcquant/etfmin/20240229.feather')
        self.file('data/DataBase/DB_trade/min/scratch/test')
        scan, report = generate_report(self.root, self.root / 'report.html')
        nodes = self.nodes(scan.node)
        node = nodes[dataset]
        self.assertEqual(node.file_count, 7)
        self.assertEqual(set(node.years), {'2023', '2024', '2025'})
        backup = nodes[f'{dataset}/.pre_backup']
        self.assertEqual(backup.size, (hidden.stat().st_blocks + hidden.parent.stat().st_blocks) * 512)
        self.assertEqual(node.years['2023'].size, 0)
        group = node.years['2024']
        self.assertEqual((group.files, group.first, group.last), (2, '2024-02-29', '2024-03-01'))
        self.assertEqual(group.size, (first.stat().st_blocks + second.stat().st_blocks) * 512)
        self.assertNotIn('data/DataBase/DB_trade/min/scratch', nodes)
        page = report.read_text()
        self.assertIn(f'data-path="{dataset}/2024"', page)
        self.assertIn(f'data-path="{dataset}/.pre_backup"', page)
        self.assertIn('<small class="kind">Multiple files</small>', page)
        self.assertNotIn(f'data-path="{dataset}/.pre_backup/20230101.feather"', page)
        self.assertIn('class="load-next"', page.split(f'data-path="{dataset}"', 1)[1].split('</summary>', 1)[0])
        self.assertNotIn('20240229.feather', page)
        with StorageReportServer(report) as server:
            rows = server.children(node.node_id)['html']
            self.assertIn('20240229.feather', rows)
            self.assertNotIn('Multiple files', rows)

    def test_sparse_hardlinks_and_symlinks(self):
        path = self.file('a/data')
        (self.root / 'b').mkdir()
        os.link(path, self.root / 'b' / 'duplicate')
        (self.root / 'link').symlink_to(self.root, target_is_directory=True)
        (self.root / 'broken').symlink_to(self.root / 'absent')
        with (self.root / 'sparse').open('wb') as stream:
            stream.truncate(64 * 1024 * 1024)
        scan = scan_storage(self.root)
        nodes = self.nodes(scan.node)
        self.assertEqual(nodes['b'].size, (self.root / 'b').stat().st_blocks * 512)
        self.assertEqual(nodes['link'].size, (self.root / 'link').lstat().st_blocks * 512)
        self.assertFalse(nodes['link'].children)
        self.assertLess(scan.node.size, 64 * 1024 * 1024)
        self.assertTrue(scan.node.complete)
        self.assertEqual(scan.node.file_count, 3)
        self.assertEqual(nodes['b'].file_count, 1)
        if sys.platform.startswith('linux'):
            du = subprocess.check_output(['du', '-s', '-B1', str(self.root)], text=True)
            self.assertEqual(scan.node.size, int(du.split()[0]))

    def test_recursive_file_counts_and_date_ranges_in_snapshot(self):
        folder = 'data/DataBase/trade/day'
        for name in ('2024/day.20240229.feather', '2025/day.20250102.feather',
                     '2025/day.20250230.feather', 'notes.txt'):
            self.file(f'{folder}/{name}')
        (self.root / folder / '20991231').mkdir()
        (self.root / 'empty').mkdir()
        scan, report = generate_report(self.root, self.root / 'report.html')
        node = self.nodes(scan.node)[folder]
        self.assertEqual(node.file_count, 4)
        self.assertEqual((node.date_start, node.date_end), ('2024-02-29', '2025-01-02'))
        self.assertEqual(scan.node.file_count, 4)
        self.assertEqual(self.nodes(scan.node)['empty'].file_count, 0)
        self.assertIsNone(self.nodes(scan.node)['empty'].date_start)
        self.assertIn('4 files · Dates: 2024-02-29 → 2025-01-02', report.read_text())
        with StorageReportServer(report) as server:
            rendered = server.children(node.node_id)['html']
            self.assertIn('2 files · Dates: 2025-01-02 → 2025-01-02', rendered)
            self.assertIn('0 files', rendered)
            self.assertNotIn('Dates: 2099', rendered)

    def test_archive_files_count_toward_size_without_changing_business_dates(self):
        folder = 'data/DataBase/DB_financial/cashflow/2025'
        self.file(f'{folder}/cashflow.20250630.feather')
        archive = self.file(f'{folder}/.filing_history/cashflow.20250630/sha34391125.feather')
        self.file(f'{folder}/another.20250930.feather')
        self.file(f'{folder}/cashflow.20260930.feather')
        self.file('data/Miscellaneous/Rcquant/secmin/20250930.feather')
        self.file('data/Miscellaneous/Rcquant/.sec_none_migration/secmin/98721210.feather')
        self.file('.git/objects/ab/opaque96680226')
        scan = scan_storage(self.root)
        nodes = self.nodes(scan.node)
        archived = nodes[f'{folder}/.filing_history']
        self.assertGreaterEqual(archived.size, archive.stat().st_blocks * 512)
        self.assertEqual(archived.file_count, 1)
        self.assertIsNone(archived.date_start)
        self.assertEqual(nodes[folder].date_end, '2025-06-30')
        self.assertEqual(scan.node.date_end, '2025-09-30')
        self.assertEqual(scan.node.file_count, 7)

    def test_errors_propagate_without_aborting(self):
        self.file('blocked/a')
        self.file('good/a')
        original = os.scandir

        def scandir(path):
            if not isinstance(path, int) and Path(path).name == 'blocked':
                raise PermissionError('test denied')
            return original(path)

        with patch('os.scandir', side_effect=scandir):
            scan = scan_storage(self.root)
        self.assertFalse(scan.node.complete)
        self.assertEqual(scan.error_count, 1)
        self.assertIn('good', self.nodes(scan.node))
        self.assertFalse(self.nodes(scan.node)['blocked'].complete)

    def test_html_escaping_and_exclusive_output(self):
        (self.root / '<script>alert("x")<').mkdir()
        scan = scan_storage(self.root)
        rendered = render_html(scan)
        self.assertIn('&lt;script&gt;', rendered)
        self.assertNotIn('<script>alert', rendered)
        self.assertIn('id="search"', rendered)
        self.assertIn('id="sort"', rendered)
        self.assertNotIn('src="https:', rendered)
        output = write_report(scan, self.root / 'report.html')
        self.assertEqual(output.read_text(), rendered)
        with self.assertRaises(FileExistsError):
            write_report(scan, output)

    def test_disappearing_file_marks_ancestors_incomplete(self):
        path = self.file('data/DataBase/test/dataset/gone').resolve()
        original = Path.lstat

        def lstat(candidate):
            if candidate == path:
                raise FileNotFoundError('disappeared during scan')
            return original(candidate)

        with patch.object(Path, 'lstat', lstat):
            scan = scan_storage(self.root)
        self.assertEqual(scan.error_count, 1)
        self.assertFalse(scan.node.complete)
        self.assertFalse(self.nodes(scan.node)['data/DataBase/test/dataset'].complete)

    def test_unsupported_allocated_metric(self):
        from types import SimpleNamespace
        original = Path.stat

        def no_blocks(path, **kwargs):
            info = original(path, **kwargs)
            return SimpleNamespace(st_mode=info.st_mode)

        with patch.object(Path, 'stat', no_blocks), self.assertRaisesRegex(RuntimeError, 'st_blocks'):
            scan_storage(self.root)

    def test_default_email_attachment_and_failure(self):
        from src.proj.util.web.emailer import Email
        for outcome in (True, False, RuntimeError('simulated SMTP failure')):
            with self.subTest(outcome=outcome), patch.object(Email, 'send') as send:
                if isinstance(outcome, Exception):
                    send.side_effect = outcome
                else:
                    send.return_value = outcome
                result = ProjectStorageReport.go(root=self.root)
                assert result is not None
                self.assertEqual(result['report'].parent, self.root.resolve()/'results/custom/storage_reports')
                self.assertTrue(result['report'].is_file())
                self.assertTrue(result['report'].with_suffix('.sqlite3').is_file())
                self.assertEqual(result['email_sent'], outcome is True)
                self.assertEqual(send.call_args.kwargs['attachments'], [result['report']])
                self.assertIsNone(send.call_args.kwargs['recipient'])
                self.assertFalse(send.call_args.kwargs['project_attachments'])

    def test_email_disabled_and_explicit_recipient(self):
        from src.proj.util.web.emailer import Email
        with patch.object(Email, 'send', return_value=True) as send:
            result = ProjectStorageReport.go(root=self.root, output='offline.html', email=False)
            assert result is not None
            send.assert_not_called()
            self.assertIsNone(result['email_sent'])
            ProjectStorageReport.go(root=self.root, recipient='test@example.invalid')
            self.assertEqual(send.call_args.kwargs['recipient'], 'test@example.invalid')

    def test_interactive_defaults(self):
        from src.api.cli import computer
        from types import SimpleNamespace
        with patch.object(computer, 'PATH', SimpleNamespace(production=self.root)), \
             patch('sys.stdin.isatty', return_value=True), patch('sys.stdout.isatty', return_value=True), \
             patch('src.api.interaction.prompts.prompt_text') as path_prompt, \
             patch('src.api.interaction.prompts.prompt_confirm', return_value=False) as confirm:
            result = ProjectStorageReport.go(email=False)
            assert result is not None
        confirm.assert_called_once()
        path_prompt.assert_not_called()
        self.assertEqual(result['scan'].root, self.root.resolve())

    def snapshot(self):
        self.file('models/nn/gru/archive/0/2025/a')
        self.file('models/nn/gru/snapshot/a')
        (self.root / 'models/nn/gru/empty').mkdir()
        (self.root / 'models/nn/gru/link').symlink_to(self.root, target_is_directory=True)
        return generate_report(self.root, self.root / 'report.html')

    def test_deep_snapshot_and_no_rescan(self):
        scan, report = self.snapshot()
        default = self.nodes(scan.node)
        self.assertNotIn('models/nn/gru/archive', default)
        self.assertTrue(default['models/nn/gru'].has_children)
        with StorageReportServer(report) as server:
            rows = {row['path']: row for row in server.connection.execute('SELECT * FROM nodes')}
            self.assertIn('models/nn/gru/archive/0/2025', rows)
            for path, node in default.items():
                self.assertEqual(rows[path]['size'], node.size)
            parent = rows['models/nn/gru']
            # Mutating a file after generation must never change the indexed result.
            self.file('models/nn/gru/archive/0/2025/a', b'changed')
            result = server.children(parent['node_id'])['html']
            self.assertIn('models/nn/gru/archive', result)
            self.assertNotIn('models/nn/gru/archive/0', result)
            self.assertIn('class="load-next"', result)
            self.assertEqual(result, server.children(parent['node_id'])['html'])
            for leaf in ('empty', 'link'):
                self.assertFalse(rows[f'models/nn/gru/{leaf}']['has_children'])
            self.assertTrue(rows['models/nn/gru/snapshot']['has_children'])
            files = server.children(rows['models/nn/gru/snapshot']['node_id'])['html']
            self.assertIn('models/nn/gru/snapshot/a', files)
            self.assertIn('class="node file"', files)
            self.assertNotIn('<details', files)
            self.assertNotIn('load-next', files)
            self.assertNotIn('本层占用', report.read_text())
            self.assertIn('const storageBase = null;', report.read_text())
            self.assertNotIn('const storageBase = null;', server.page.decode())

    def test_index_hardlinks_errors_and_safe_rendering(self):
        first = self.file('models/nn/gru/a/first')
        second = self.root / 'models/nn/gru/b'
        second.mkdir()
        os.link(first, second / 'duplicate')
        self.file('models/nn/gru/blocked/a')
        self.file('models/nn/gru/<img onerror="bad()">/a')
        original = os.scandir

        def scandir(path):
            if not isinstance(path, int) and Path(path).name == 'blocked':
                raise PermissionError('simulated')
            return original(path)

        with patch('os.scandir', side_effect=scandir):
            scan, report = generate_report(self.root, self.root / 'report.html')
        with StorageReportServer(report) as server:
            rows = {row['path']: row for row in server.connection.execute('SELECT * FROM nodes')}
            self.assertEqual(rows['models/nn/gru/b']['size'], second.stat().st_blocks * 512)
            self.assertEqual(rows['models/nn/gru/b/duplicate']['size'], 0)
            self.assertFalse(rows['models/nn/gru']['complete'])
            rendered = server.children(rows['models/nn/gru']['node_id'])['html']
            self.assertIn('&lt;img', rendered)
            self.assertNotIn('<img', rendered)
            self.assertIn('Incomplete', rendered)
        self.assertFalse(scan.node.complete)

    def test_reject_missing_corrupt_mismatched_and_foreign_index(self):
        scan = scan_storage(self.root)
        old = write_report(scan, self.root / 'old.html')
        with self.assertRaisesRegex(ValueError, 'Regenerate'):
            StorageReportServer(old)
        _, report = self.snapshot()
        with patch('src.proj.util.filesys.storage_browser.machine_identity', return_value='foreign'):
            with self.assertRaisesRegex(ValueError, 'computer'):
                StorageReportServer(report)
        original = report.read_bytes()
        report.write_bytes(original + b'changed')
        with self.assertRaisesRegex(ValueError, 'match'):
            StorageReportServer(report)
        report.write_bytes(original)
        report.with_suffix('.sqlite3').write_bytes(b'corrupt')
        with self.assertRaises(sqlite3.DatabaseError):
            StorageReportServer(report)

    def test_failed_generation_publishes_no_report(self):
        output = self.root / 'report.html'
        with patch('src.proj.util.filesys.storage_browser.SnapshotIndex.add', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                generate_report(self.root, output)
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix('.sqlite3').exists())
        self.assertFalse(list(self.root.glob('.storage-stage-*')))
        original_link = os.link

        def link(source, destination):
            if Path(destination) == output:
                raise OSError('publication failed')
            return original_link(source, destination)

        with patch('os.link', side_effect=link), self.assertRaises(OSError):
            generate_report(self.root, output)
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix('.sqlite3').exists())

    def test_http_scope_and_read_only_queries(self):
        _, report = self.snapshot()
        with StorageReportServer(report) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(server.url) as response:
                    self.assertIn('Local browsing', response.read().decode())
                    self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))
                with urllib.request.urlopen(server.url + 'children?id=1') as response:
                    self.assertEqual(json.load(response)['node_id'], 1)
                for suffix in ('children?id=999999', 'children?id=../etc/passwd',
                               'children?id=1&path=/etc/passwd', 'children?id=1&id=2',
                               '../report.html', 'index.sqlite3', 'children?id=0'):
                    with self.subTest(suffix=suffix), self.assertRaises(urllib.error.HTTPError) as raised:
                        urllib.request.urlopen(server.url + suffix)
                    self.assertEqual(raised.exception.code, 404)
                for headers in ({'Host': 'foreign.invalid'}, {'Origin': 'https://foreign.invalid'},
                                {'Sec-Fetch-Site': 'cross-site'}):
                    request = urllib.request.Request(server.url, headers=headers)
                    with self.assertRaises(urllib.error.HTTPError) as raised:
                        urllib.request.urlopen(request)
                    self.assertEqual(raised.exception.code, 403)
                with self.assertRaises(sqlite3.OperationalError):
                    server.connection.execute('DELETE FROM nodes')
            finally:
                server.shutdown()
                thread.join(timeout=3)

    def test_idle_browser_connection_does_not_block_loading(self):
        from src.proj.util.filesys.storage_browser import _ReportHandler
        _, report = self.snapshot()
        accepted = threading.Event()
        setup = _ReportHandler.setup

        def ready(handler):
            setup(handler)
            accepted.set()

        with StorageReportServer(report) as server, patch.object(_ReportHandler, 'setup', ready):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            idle = socket.create_connection(('127.0.0.1', server.server_port), timeout=2)
            try:
                self.assertTrue(accepted.wait(2))
                with urllib.request.urlopen(server.url + 'children?id=1', timeout=2) as response:
                    self.assertEqual(json.load(response)['node_id'], 1)
            finally:
                idle.close()
                server.shutdown()
                thread.join(timeout=3)

    def test_hidden_entries_remain_in_snapshot_and_totals(self):
        for path in ('.hidden/a', '~backup/a', 'normal/.file', 'normal/~file', 'normal/visible',
                     'normal/group/.cache/file', 'normal/group/~archive/file',
                     'normal/group/ordinary/.nested/file',
                     'data/DataBase/DB_trade/5min/.state/file'):
            self.file(path)
        scan, report = generate_report(self.root, self.root / 'report.html')
        nodes = self.nodes(scan.node)
        self.assertIn('.hidden', nodes)
        self.assertIn('normal/~file', nodes)
        for path in ('normal/group/.cache', 'normal/group/~archive', 'data/DataBase/DB_trade/5min/.state'):
            self.assertIn(path, nodes)
            self.assertEqual(nodes[path].file_count, 1)
            size = sum((self.root / path / name).stat().st_blocks * 512 for name in ('', 'file'))
            self.assertEqual(nodes[path].size, size)
            self.assertFalse(nodes[path].children)
        self.assertNotIn('normal/group/ordinary', nodes)
        self.assertEqual(scan.node.file_count, 9)
        self.assertEqual(scan.node.size, scan.node.own + sum(n.size for n in scan.node.children))
        page = report.read_text()
        self.assertIn('id="hide-special" type="checkbox" checked', page)
        self.assertIn('data-path="normal/group/.cache"', page)
        self.assertIn('data-path="normal/group/~archive"', page)
        self.assertIn('applySearch();', page)
        self.assertNotIn('AbortSignal.timeout', page)
        with StorageReportServer(report) as server:
            ordinary = server.connection.execute("SELECT node_id FROM nodes WHERE path='normal/group/ordinary'").fetchone()[0]
            self.assertIn('data-path="normal/group/ordinary/.nested"', server.children(ordinary)['html'])

    def test_browse_cli_stops_and_closes_service(self):
        _, report = self.snapshot()
        with patch.object(StorageReportServer, 'serve_forever', side_effect=KeyboardInterrupt), \
             patch('webbrowser.open_new_tab', return_value=True) as opened:
            ProjectStorageReport._open_local_report(report)
        self.assertTrue(opened.call_args.args[0].startswith('http://127.0.0.1:'))

    def test_interactive_prompt_before_scan_and_open_after_email(self):
        from src.proj.util.web.emailer import Email
        from src.proj.util.filesys.storage_report import generate_report as generate
        events = []
        def record_scan(*args, **kwargs):
            events.append('scan')
            return generate(*args, **kwargs)
        with patch('sys.stdin.isatty', return_value=True), patch('sys.stdout.isatty', return_value=True), \
             patch('src.proj.util.filesys.storage_report.generate_report', side_effect=record_scan), \
             patch.object(Email, 'send', side_effect=lambda *a, **kw: events.append('email') or False), \
             patch('src.api.interaction.prompts.prompt_confirm', side_effect=lambda *a, **kw: events.append('prompt') or True), \
             patch.object(ProjectStorageReport, '_open_local_report', side_effect=lambda p: events.append('open')):
            result = ProjectStorageReport.go(root=self.root)
            assert result is not None
        self.assertEqual(events, ['prompt', 'scan', 'email', 'open'])
        self.assertTrue(result['report'].is_file())
        with patch('src.api.interaction.prompts.prompt_confirm') as confirm, \
             patch('src.api.interaction.prompts.prompt_text') as prompt, \
             patch.object(ProjectStorageReport, '_open_local_report') as opened:
            ProjectStorageReport.go(root=self.root, email=False)
        confirm.assert_not_called()
        prompt.assert_not_called()
        opened.assert_not_called()

    def test_static_file_rows(self):
        self.file('readme.txt')
        self.file('src/file<name>.py')
        scan = scan_storage(self.root)
        nodes = self.nodes(scan.node)
        self.assertIn('readme.txt', nodes)
        self.assertIn('src/file<name>.py', nodes)
        page = render_html(scan)
        self.assertIn('file&lt;name&gt;.py', page)
        self.assertIn('class="node file"', page)
        self.assertIn('lang="en"', page)
        self.assertNotRegex(page, r'[\u3400-\u4dbf\u4e00-\u9fff]')

    def test_cancel_initial_prompt_does_not_scan(self):
        with patch('sys.stdin.isatty', return_value=True), patch('sys.stdout.isatty', return_value=True), \
             patch('src.api.interaction.prompts.prompt_confirm', return_value=None), \
             patch('src.proj.util.filesys.storage_report.generate_report') as generate:
            self.assertIsNone(ProjectStorageReport.go(root=self.root, email=False))
        generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
