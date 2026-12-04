"""Project version snapshots, including compatibility with older publishers."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.api.learndl_monitor.archive import version_status
from src.api.task_monitor import patch_progress
from src.api.task_monitor.remote_transport import task_key
from src.automation.artifact_exchange.core import Config
from src.automation.artifact_exchange.share import RUNTIME_STATE
from src.automation.version_patch import Patch

__all__ = []


class ProjectStatusTest(unittest.TestCase):
    def test_publisher_adds_git_and_full_patch_list_to_version_snapshot(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            config = Config(shared_root=root / 'share', state=root / 'state', results=root / 'output', source_host='server')
            first = Patch('0.7.24/001', '0.7.24', 1, 'scripts/.version_patch/0.7.24/001_backfill.py', 'digest', 120)
            second = Patch('0.7.24/002', '0.7.24', 2, 'scripts/.version_patch/0.7.24/002_verify.py', 'digest', 120)
            state = {'target': '0.7.24', 'baseline': '0.7.23', 'applied': '0.7.23', 'pending': [first, second],
                     'records': [{'patch': '0.7.23/001', 'status': 'success', 'started': 10., 'finished': 20.}],
                     'ready': False, 'failed': None}
            commit = 'f' * 40
            with (patch.object(patch_progress.version_patch, 'ledger_path', return_value=root / 'ledger.sqlite'),
                  patch.object(patch_progress.version_patch, 'status', return_value=state),
                  patch.object(patch_progress.subprocess, 'check_output',
                               side_effect=[f'{commit}\0{100}\0Release', 'master', f'{commit}\0HEAD@{{101 -0500}}']),
                  patch.object(patch_progress, 'RUNTIME_STATE') as route):
                route.root.return_value = root / 'share'
                patch_progress.publish(root, root, config)
            path, result = route.publish_json.call_args.args
            self.assertEqual(path.parent.name, task_key('server'))
            self.assertEqual(result['patch'], first.id)
            self.assertEqual(result['remaining'], 2)
            self.assertEqual([item['id'] for item in result['pending_patches']], [first.id, second.id])
            self.assertEqual(result['last_patch_at'], 20.)
            self.assertEqual(result['git']['revision'], commit)
            self.assertEqual(result['git']['commit_at'], 100)
            self.assertEqual(result['git']['checkout_at'], 101)

    def test_old_remote_snapshot_keeps_patch_status_and_reports_staleness(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            config = Config(shared_root=root / 'share', state=root / 'state', results=root / 'output', source_host='local')
            share = RUNTIME_STATE.root(config.shared_root)
            for host, data in (
                ('local', {'target': 'old'}),
                ('server', {'target': '0.7.23', 'applied': '0.7.22', 'status': 'pending', 'remaining': 3,
                            'patch': '0.7.23/001', 'error': 'private', 'sampled_at': 10}),
            ):
                RUNTIME_STATE.publish_json(share / task_key(host) / patch_progress.FILENAME, dict(host=host, **data))
            with (patch.object(version_status.Config, 'load', return_value=config),
                  patch.object(version_status, 'project_snapshot', return_value={'target': '0.7.24'}),
                  patch.object(version_status.time, 'time', return_value=120)):
                local, server = version_status.project_status(root, root, guest=True)
            self.assertEqual(local['version']['target'], '0.7.24')
            self.assertTrue(server['stale'])
            self.assertEqual(server['version']['remaining'], 3)
            self.assertNotIn('git', server['version'])
            self.assertNotIn('error', server['version'])


if __name__ == '__main__':
    unittest.main()
