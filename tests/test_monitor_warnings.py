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
    def test_patch_failure_interruption_and_retry_remain_visible_until_ready(self):
        phases = [
            ('pending', 'Upgrade pending', ''), ('running', 'Applying patch', ''),
            ('failed', 'Patch failed', 'Verification failed on fixture'),
            ('running', 'Applying patch', ''), ('interrupted', 'Patch interrupted', 'Worker exited'),
            ('unconfirmed', 'Awaiting patch reconciliation', ''), ('running', 'Applying patch', ''),
            ('ready', '', ''),
        ]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'runtime' / task_key('server') / FILENAME
            path.parent.mkdir(parents=True)
            for phase, title, error in phases:
                with self.subTest(phase=phase):
                    progress = dict(status=phase, sampled_at=100, patch='0.7.18/001', attempt=2, error=error)
                    path.write_text(json.dumps(dict(progress, host='server')), encoding='utf-8')
                    with patch('src.api.task_monitor.patch_progress.snapshot', return_value=progress):
                        warnings = _collect(root, root, root, 'local', now=175)
                    if phase == 'ready':
                        self.assertEqual(warnings, [])
                        continue
                    local, remote = warnings
                    self.assertEqual(local['title'][1], title)
                    self.assertEqual(remote['title'][1], title + ' at last sync')
                    fields = [field for field in local['fields'] if field['label'][1] != 'Next step']
                    self.assertEqual(fields, remote['fields'][:-1])
                    actions = {'pending': ['upgrade'], 'failed': ['retry'], 'interrupted': ['retry']}
                    self.assertEqual(local['solutions'], actions.get(phase, []))
                    self.assertEqual(remote['solutions'], [])
                    details = {field['label'][1]: field['value'] for field in local['fields']}
                    self.assertEqual(details['Attempt'], 2)
                    self.assertEqual(details.get('Reason', ''), error)
                    if error:
                        self.assertEqual(local['level'], 'error')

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
