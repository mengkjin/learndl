"""Check independent monitor imports, shared HTTP assets and source fingerprints."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from src.api.learndl_monitor.console_assets import CONSOLE_ASSETS
from src.api.task_monitor.launch import create_server
from src.api.web.page_assets import PAGE_ASSETS

__all__ = ['WebComponentsTest']

_ROOT = Path(__file__).resolve().parents[2]


class WebComponentsTest(unittest.TestCase):
    def test_cold_imports_and_restart_probe_are_independent(self):
        for entry, forbidden in (
            ('src.api.task_monitor.launch', 'src.api.learndl_monitor'),
            ('src.api.learndl_monitor.experiments', 'src.api.task_monitor'),
        ):
            with self.subTest(entry=entry):
                subprocess.run([sys.executable, '-B', '-c', """
import importlib
import sys
from src.api.web import access, page_assets, restart_control, service_activity, service_code, warning, warnings

assert 'src.api.learndl_monitor' not in sys.modules
assert 'src.api.task_monitor' not in sys.modules
importlib.import_module(sys.argv[1])
assert sys.argv[2] not in sys.modules
assert 'src.api.web.service_code' in sys.modules
assert 'src/api/web/access.py' in service_code.project_code(0)
""", entry, forbidden], cwd=_ROOT, check=True, timeout=30)

    def test_page_references_match_asset_registries(self):
        for app, assets in (('task_monitor', PAGE_ASSETS), ('learndl_monitor', CONSOLE_ASSETS)):
            for page in (_ROOT / 'src/api' / app).rglob('*.html'):
                with self.subTest(page=page):
                    urls = set(re.findall(r'/monitor-[a-z0-9.-]+', page.read_text()))
                    self.assertFalse(urls.difference(assets))
        self.assertEqual(PAGE_ASSETS, {url: CONSOLE_ASSETS[url] for url in PAGE_ASSETS})

    def test_task_server_serves_shared_assets_only(self):
        opener = build_opener(ProxyHandler({}))
        with create_server(0, center=object()) as server:
            worker = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05})
            worker.start()
            root = f'http://127.0.0.1:{server.server_port}'
            try:
                for url, (source, mime) in PAGE_ASSETS.items():
                    with self.subTest(url=url), opener.open(root + url, timeout=5) as response:
                        self.assertEqual(response.headers.get_content_type(), mime)
                        self.assertEqual(response.headers['Cache-Control'], 'no-store')
                        data = response.read()
                        if mime == 'image/png':
                            self.assertTrue(data.startswith(b'\x89PNG'))
                        else:
                            self.assertEqual(data, source.read_bytes())
                with self.assertRaises(HTTPError) as blocked:
                    opener.open(root + '/monitor-compare-view.js', timeout=5)
                with blocked.exception as error:
                    self.assertEqual(error.code, 403)
            finally:
                server.shutdown()
                worker.join(timeout=5)
