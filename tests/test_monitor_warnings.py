"""Read-only warning feed tests with temporary patch snapshots."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.api.learndl_monitor.warnings import _collect
from src.api.task_monitor.patch_progress import FILENAME
from src.api.task_monitor.remote_transport import task_key


class MonitorWarningTest(unittest.TestCase):
    def test_collects_pending_local_and_synced_hosts_without_duplicates(self):
        pending = {'status': 'pending', 'applied': '0.7.16', 'target': '0.7.17', 'remaining': 2,
                   'patch': '0.7.17/001', 'script': '001_example.py', 'sampled_at': 100}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)

            def write(host, **overrides):
                file = root / 'runtime' / task_key(host) / FILENAME
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(dict(pending, host=host, **overrides)), encoding='utf-8')
                return file

            write('local')
            write('old server')
            current = write('current server', sampled_at=165)
            malformed = write('invalid server')
            malformed.write_text('{', encoding='utf-8')

            with patch('src.api.task_monitor.patch_progress.snapshot', return_value=pending):
                warnings = _collect(root, root / 'private', root, 'local', now=175)
                self.assertEqual(len(warnings), 3)
                by_id = {warning['id']: warning for warning in warnings}
                self.assertEqual(by_id['upgrade:local']['source'], ('本机', 'Local'))
                self.assertEqual(by_id['upgrade:' + task_key('old server')]['title'][1],
                                 'Upgrade pending at last sync')
                fresh = by_id['upgrade:' + task_key('current server')]
                self.assertEqual(fresh['title'][1], 'Upgrade pending')
                self.assertEqual(fresh['sampled_at'], 165)
                self.assertIn({'label': ('目标版本', 'Target version'), 'value': '0.7.17'}, fresh['fields'])
                current.write_text(json.dumps({'host': 'current server', 'status': 'ready'}), encoding='utf-8')
                self.assertEqual(len(_collect(root, root / 'private', root, 'local', now=175)), 2)
