"""Validate server summary publication, privacy and disconnected reads."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.api.learndl_monitor.archive import host_summary, version_status
from src.api.task_monitor.patch_progress import FILENAME as VERSION_FILENAME
from src.automation.artifact_exchange.core import Config
from src.automation.artifact_exchange.share import RUNTIME_STATE
from src.automation.scheduling import host_status
from src.shared.file_ops import atomic_json
from src.shared.resource.host import GPUUsage, ResourceSnapshot


class HostStatusTest(unittest.TestCase):
    def test_tick_failure_does_not_interrupt_accounting(self):
        from types import SimpleNamespace
        from src.api.task_monitor import remote

        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        config = Config(enabled=True, role='publisher', state=root / 'private',
                        shared_root=root / 'share', source_host='fixture')
        with (patch.object(remote, 'settings', return_value=(config, True)),
              patch('src.api.task_monitor.core.TaskMonitorRepository', return_value=SimpleNamespace(runtime_dir=root)),
              patch('src.api.task_monitor.patch_progress.publish', side_effect=OSError('share full')),
              patch.object(host_status, 'state_dir', return_value=root / 'control'),
              patch('psutil.boot_time', return_value=10),
              patch.object(host_status, 'sample_resources', return_value=ResourceSnapshot(
                  100.2, None, 0.0, None, (), ())),
              patch('src.automation.scheduling.gpu_accounting.collect_gpu_time') as accounting):
            with self.assertRaisesRegex(OSError, 'share full'):
                remote.publish_once()
        accounting.assert_called_once()

    def test_publish_is_bounded_and_preserves_real_zero_and_independent_input_times(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = Config(shared_root=root / 'share', source_host='server')
            runtime, private = root / 'runtime', root / 'private'
            path = host_status.host_directory(config.shared_root, config.source_host)
            atomic_json(path / VERSION_FILENAME, {'git': {'revision': 'a' * 40},
                        'upstream': {'revision': 'b' * 40, 'sampled_at': 40}})
            atomic_json(runtime / 'scheduling' / 'installation-check.json', {'event': 'current'})
            atomic_json(runtime / 'task_watchdog' / 'state.json', {
                'jobs': {'idle_worklist': {'last_success_at': 75, 'stats': {'idle_worklist': 'fit lock occupied'}}},
            })
            sample = ResourceSnapshot(100.2, (2000., 4000., 50.), 0., None,
                                      (GPUUsage('0', 'GPU', 0., 1000., 0.),), ('/private-error',))
            business = {'sampled_at': 99, 'services': {'idle_worklist': {
                'status': 'waiting', 'training': [{'phase': 'queued', 'schedule': '/private-schedule'}]},
                'weekly_update': {'status': 'idle', 'last_completed_at': 52}}}
            with (patch('psutil.boot_time', return_value=10),
                  patch.object(host_status.time, 'time', return_value=100),
                  patch.object(host_status, 'state_dir', return_value=root / 'control'),
                  patch.object(host_status, 'sample_resources', return_value=sample) as probe):
                host_status.publish_host_status(config, root, runtime, private, business=business)
                host_status.publish_host_status(config, root, runtime, private, business=business)
            probe.assert_called_once()
            out = path / host_status.FILENAME
            payload = out.read_text()
            self.assertLess(out.stat().st_size, 8192)
            self.assertNotIn('/private-', payload)
            document = json.loads(payload)
            self.assertEqual(document['git']['checkout'], 'a' * 40)
            self.assertEqual(document['git']['upstream_sampled_at'], 40)
            self.assertIsNone(document['git']['running_revision'])
            self.assertEqual(document['installation'], {'state': 'unknown', 'checked_at': None})
            self.assertEqual(document['queue']['reason'], 'busy')
            self.assertEqual(document['queue']['queued'], 1)
            self.assertEqual(document['queue']['checked_at'], 75)
            self.assertEqual(document['resources']['gpus'][0]['utilization'], 0)
            self.assertEqual(document['resources']['sampled_at'], 100.2)
            self.assertEqual(document['services']['weekly_update']['last_completed_at'], 52)
            self.assertIsNone(document['backup']['recovery_verified_at'])

    def test_old_corrupt_restarted_and_expiring_snapshots_for_both_roles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            host = 'server'
            path = host_status.host_directory(root, host) / host_status.FILENAME
            fields = {'schema': 1, 'source_host': host, 'sampled_at': 100, 'generation': 50,
                             'rollback': {'state': 'protected', 'request_id': 'original',
                                          'trusted': 20261031}}
            self.assertIsNone(host_summary.summary(root, host, now=110, guest=False))
            atomic_json(path, fields)
            first = host_summary.summary(root, host, now=110, guest=False)
            assert first is not None
            self.assertEqual(first['status']['rollback']['request_id'], 'original')
            self.assertEqual(first['received_at'], 110)
            atomic_json(path, {**fields, 'sampled_at': 95, 'rollback': {'state': 'clear'}})
            second = host_summary.summary(root, host, now=170, guest=True)
            assert second is not None
            self.assertEqual(second['freshness'], 'waiting')
            self.assertEqual(second['status']['rollback']['state'], 'protected')
            self.assertIsNone(second['status']['rollback']['request_id'])
            path.write_text('{')
            stale = host_summary.summary(root, host, now=281, guest=False)
            assert stale is not None
            self.assertEqual(stale['freshness'], 'stale')
            atomic_json(path, {**fields, 'sampled_at': 2000})
            self.assertEqual(host_summary.summary(root, host, now=285, guest=False), stale)
            atomic_json(path, {**fields, 'sampled_at': 284, 'generation': 280})
            restarted = host_summary.summary(root, host, now=285, guest=True)
            assert restarted is not None
            self.assertEqual(restarted['freshness'], 'current')
            self.assertEqual(restarted['received_at'], 285)

    def test_project_console_combines_two_servers_without_mixing_host_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = Config(shared_root=root / 'share', source_host='mac')
            for host, revision in (('linux-one', 'a' * 40), ('linux-two', 'b' * 40)):
                folder = host_status.host_directory(config.shared_root, host)
                RUNTIME_STATE.publish_json(folder / VERSION_FILENAME,
                    {'host': host, 'target': '0.7.32', 'git': {'revision': revision}, 'sampled_at': 100})
                RUNTIME_STATE.publish_json(folder / host_status.FILENAME,
                    {'schema': 1, 'source_host': host, 'sampled_at': 100, 'generation': 50,
                     'git': {'checkout': revision}})
            with (patch.object(version_status.Config, 'load', return_value=config),
                  patch.object(version_status, 'project_snapshot', return_value={'target': '0.7.32'}),
                  patch.object(version_status.time, 'time', return_value=105)):
                rows = version_status.project_status(root, root)
            self.assertEqual(len(rows), 3)
            observed = {row['host']: row['summary']['status']['git']['checkout']
                        for row in rows if 'summary' in row}
            self.assertEqual(observed, {'linux-one': 'a' * 40, 'linux-two': 'b' * 40})
