"""Exercise storage UI APIs, incremental progress and email with temporary data."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.api.learndl_monitor import storage
from src.proj.util.filesys.storage_browser import StorageReportServer
from src.proj.util.filesys.storage_report import generate_report

__all__ = []


class StorageServiceTest(unittest.TestCase):
    def test_failed_publication_keeps_previous_private_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'storage.json'
            storage._publish_record(path, 'http://localhost/old')
            old = path.read_bytes()
            self.assertEqual(json.loads(old)['url'], 'http://localhost/old')
            if os.name != 'nt':
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with patch.object(Path, 'replace', side_effect=OSError('publish failed')):
                with self.assertRaisesRegex(OSError, 'publish failed'):
                    storage._publish_record(path, 'http://localhost/new')
            self.assertEqual(path.read_bytes(), old)
            self.assertEqual(list(path.parent.iterdir()), [path])
            storage._publish_record(path, 'http://localhost/new')
            self.assertEqual(json.loads(path.read_bytes())['control'], 'http://localhost/new/scan')

    def test_progress_snapshot_email_and_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'sample.txt').write_text('test')
            _, report = generate_report(root, root / 'snapshot.html')
            from src.automation.artifact_exchange.storage_insights import daily_storage_reports, embed_metadata, metadata
            remote = root / 'share/persistent/storage_insights/server/latest.html'
            remote.parent.mkdir(parents=True)
            remote.write_text(embed_metadata(report.read_text(), dict(
                metadata(report.read_text()), source_host='server', complete=False)))
            servers = []
            ready = threading.Event()
            entered = threading.Event()
            release = threading.Event()
            calls = []

            def report_run(instance):
                calls.append(instance.kwargs['email'])
                instance.kwargs['progress']('Scanned 100 entries: sample')
                entered.set()
                self.assertTrue(release.wait(10))
                return {'report': report, 'email_sent': instance.kwargs['email']}

            # Reserve a port, then keep it bound through the server factory.
            reserved = ThreadingHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler)
            port = reserved.server_port
            reserved.server_close()

            def fixed_server(address, handler):
                server = ThreadingHTTPServer(address, handler)
                servers.append(server)
                ready.set()
                return server

            def snapshot_server(path):
                server = StorageReportServer(path)
                servers.append(server)
                return server

            with patch('src.api.calls.computer.ProjectStorageReport.run', report_run), \
                    patch('src.automation.artifact_exchange.core.Config.load', return_value=SimpleNamespace(shared_root=root / 'share', source_host='laptop', enabled=False, role='receiver')), \
                    patch('src.automation.artifact_exchange.storage_insights.publish_daily_safe') as publisher, \
                    patch('src.proj.PATH', SimpleNamespace(production=root)), \
                    patch('src.proj.MACHINE.emailable', True), \
                    patch('src.proj.util.web.emailer.Email.send', return_value=True) as email, \
                    patch('src.proj.util.filesys.storage_browser.StorageReportServer', snapshot_server), \
                    patch.object(storage, 'STATE', root / 'state'), \
                    patch.dict(storage.SERVICES, storage=dict(storage.SERVICES['storage'], port=port)), \
                    patch.object(storage, 'ThreadingHTTPServer', fixed_server):
                worker = threading.Thread(target=storage.main, daemon=True)
                worker.start()
                try:
                    self.assertTrue(ready.wait(10))
                    record = root / 'state/storage.json'
                    for _ in range(100):
                        if record.exists():
                            break
                        time.sleep(.01)
                    address = json.loads(record.read_text())['url']
                    origin = f'http://127.0.0.1:{port}'

                    def status():
                        with urlopen(address + '/status', timeout=5) as response:
                            return json.load(response)

                    def post(action, body=b'{}', request_origin=origin):
                        return urlopen(Request(address + '/' + action, data=body,
                                               headers={'Origin': request_origin}), timeout=5)

                    self.assertFalse(status()['busy'])
                    self.assertTrue(status()['email_available'])
                    self.assertEqual(calls, [])
                    self.assertEqual(status()['local_host'], 'laptop')
                    source = status()['sources'][0]
                    self.assertEqual(source['source_host'], 'server')
                    self.assertEqual(source['warnings']['partial']['id'], 'storage-partial:server')
                    self.assertEqual(source['warnings']['newer']['id'], 'storage-newer:server')
                    self.assertEqual(source['warnings']['newer']['fields'][0]['value'], source['finished'])
                    with urlopen(address + '/remote/server', timeout=5) as response:
                        self.assertIn('sandbox allow-scripts', response.headers['Content-Security-Policy'])
                        remote_page = response.read()
                        self.assertIn(b'Project Storage Report', remote_page)
                        self.assertIn(b'color-scheme: dark', remote_page)
                        self.assertIn(b'learndl-storage-language', remote_page)
                    self.assertEqual(calls, [])
                    with post('scan', b'{"email":false}') as response:
                        self.assertEqual(response.status, 202)
                    self.assertTrue(entered.wait(10))
                    self.assertTrue(status()['busy'])
                    self.assertEqual(status()['progress'], ['Scanned 100 entries: sample'])
                    with self.assertRaises(HTTPError) as conflict:
                        post('scan')
                    self.assertEqual(conflict.exception.code, 409)
                    with self.assertRaises(HTTPError) as forbidden:
                        post('scan', request_origin='http://example.org')
                    self.assertEqual(forbidden.exception.code, 403)
                    release.set()
                    for _ in range(100):
                        if not status()['busy']:
                            break
                        time.sleep(.02)
                    self.assertEqual(calls, [False])
                    legacy = HTTPConnection('127.0.0.1', port, timeout=5)
                    legacy.request('GET', address.removeprefix(origin) + '?lang=en')
                    response = legacy.getresponse()
                    self.assertEqual(response.status, 302)
                    archive_port = storage.SERVICES['experiments']['port']
                    self.assertEqual(response.headers['Location'], f'http://127.0.0.1:{archive_port}/storage?lang=en')
                    legacy.close()
                    with urlopen(address + '/snapshot/?view=2&lang=zh', timeout=5) as response:
                        snapshot_page = response.read()
                        self.assertIn(b'/snapshot/', snapshot_page)
                        self.assertIn(b'color-scheme: dark', snapshot_page)
                        self.assertIn(b'learndl-storage-language', snapshot_page)
                    self.assertNotIn('color-scheme:dark', report.read_text())
                    with post('scan') as response:
                        self.assertEqual(response.status, 202)
                    for _ in range(100):
                        if not status()['busy']:
                            break
                        time.sleep(.02)
                    self.assertEqual(calls, [False, True])
                    self.assertEqual(status()['scan_revision'], 2)
                    self.assertEqual(publisher.call_count, 2)
                    publisher.assert_called_with(root, 0, force=True, report=report)
                    with post('email') as response:
                        self.assertEqual(response.status, 202)
                    for _ in range(100):
                        if not status()['busy']:
                            break
                        time.sleep(.02)
                    email.assert_called_once()
                    self.assertEqual(email.call_args.kwargs['attachments'], [report])

                    previous_revision = status()['revision']
                    (root / 'from-daily-update.txt').write_text('new snapshot')
                    _, daily = generate_report(root, daily_storage_reports(root) / 'storage_daily.html')
                    for _ in range(100):
                        current = status()
                        if current['snapshot'] == daily.name:
                            break
                        time.sleep(.02)
                    self.assertEqual(current['snapshot'], daily.name)
                    self.assertGreater(current['revision'], previous_revision)
                    with urlopen(address + '/snapshot/', timeout=5) as response:
                        page = response.read()
                        self.assertIn(b'from-daily-update.txt', page)
                        self.assertIn(f"/snapshot/{current['revision']}/".encode(), page)
                    with self.assertRaises(HTTPError) as expired:
                        urlopen(address + f'/snapshot/{previous_revision}/children?id=1', timeout=5)
                    self.assertEqual(expired.exception.code, 409)
                    self.assertEqual(calls, [False, True])
                    with patch('src.proj.MACHINE.emailable', False):
                        self.assertFalse(status()['email_available'])
                        with post('scan', b'{"email":true}') as response:
                            self.assertEqual(response.status, 202)
                        for _ in range(100):
                            current = status()
                            if not current['busy']:
                                break
                            time.sleep(.02)
                        self.assertFalse(current['busy'])
                        self.assertEqual(current['scan_revision'], 3)
                        self.assertEqual(current['error'], '')
                        self.assertEqual(calls, [False, True, False])
                        with self.assertRaises(HTTPError) as disabled:
                            post('email')
                        self.assertEqual(disabled.exception.code, 409)
                        email.assert_called_once()
                        self.assertEqual(status()['error'], '')
                finally:
                    release.set()
                    for server in servers:
                        server.shutdown()
                        server.server_close()
                    worker.join(5)


if __name__ == '__main__':
    unittest.main()
