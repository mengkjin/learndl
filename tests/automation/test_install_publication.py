"""Check remote installation evidence using local files without launching any service."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.ops.scheduling import host_status, install_check, upgrade_mail_store
from src.shared.artifact_config import Config
from src.shared.file_ops import atomic_json

__all__ = ['InstallPublicationTest']

_HEAD = 'a' * 40


class InstallPublicationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runtime = self.root / 'runtime'
        self.directory = self.runtime / 'scheduling'
        self.check = self.directory / 'installation-check.json'
        self.request = self.root / 'installation' / 'current.json'
        self.enterContext(patch.object(host_status, 'state_dir', return_value=self.root / 'control'))
        self.enterContext(patch.object(install_check, 'runtime_dir', return_value=self.directory))
        self.enterContext(patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.directory))
        self.enterContext(patch.object(install_check, 'installed_config', return_value=None))
        self.enterContext(patch.object(install_check.subprocess, 'run', return_value=Mock(stdout=_HEAD)))

    def test_publish_binds_actual_diff_while_only_sharing_bounded_names(self):
        config = Config(shared_root=self.root / 'shared', source_host='server')
        folder = host_status.host_directory(config.shared_root, 'server')
        changes = {'/private/worker.json': 'secret', 'learndl-watchdog.service': 'secret',
                   'private note': 'secret', 'installed.json': 'secret'}
        atomic_json(folder / 'version-patch.json', {'git': {'revision': _HEAD}})
        install_check.notify('authorization required', changes,
                             {'host': 'server', 'config_dir': '/private/config'}, checked_at=95)
        with (patch('psutil.boot_time', return_value=10),
              patch.object(host_status.time, 'time', return_value=100),
              patch.object(host_status, 'sample_resources', side_effect=OSError)):
            host_status.publish_host_status(config, self.root, self.runtime, self.root / 'private', business={})
        path = folder / host_status.FILENAME
        self.assertNotIn('private', path.read_text())
        self.assertNotIn('secret', path.read_text())
        status = host_status.read_host_status(path, host='server', now=101)
        assert status is not None
        row = status['installation']
        self.assertEqual((row['state'], row['phase'], row['checked_at']), ('drift', 'authorization_required', 95))
        self.assertEqual(row['revision'], _HEAD)
        self.assertEqual(row['digest'], install_check.change_digest(changes))
        self.assertEqual(row['changes'], ['worker.json', 'installed.json', 'learndl-watchdog.service'])
        self.assertEqual(row['change_count'], 4)
        self.assertNotEqual(row['digest'], json.loads(self.check.read_text())['digest'])

    def test_registration_pending_expiry_and_repair_suppress_repeat_approval(self):
        atomic_json(self.check, {'event': 'authorization required', 'checked_at': 98})
        for phase, expires, expected, reason in (
                ('registering', 120, 'registering', 'unknown'),
                ('waiting', 120, 'waiting', 'busy'),
                ('draining', 120, 'waiting', 'draining'),
                ('waiting', 99, 'cancelled', 'expired'),
                ('installing', 99, 'installing', 'unknown'),
                ('repair_required', 99, 'blocked', 'repair_required')):
            with self.subTest(phase=phase, expires=expires):
                atomic_json(self.request, {'phase': phase, 'created_at': 85, 'expires_at': expires,
                                           'last_failure': 'sensitive' if phase == 'waiting' else None,
                                           'admission_plan': {'details': 'sensitive'}})
                row = host_status._installation(self.root, self.runtime, 100)
                self.assertEqual((row['phase'], row['reason']), (expected, reason))
                self.assertNotIn('sensitive', json.dumps(row))
        self.request.write_text('invalid')
        self.assertEqual(host_status._installation(self.root, self.runtime, 100)['phase'], 'blocked')

    def test_new_check_supersedes_previous_receipt_and_success_requires_verification(self):
        atomic_json(self.check, {'event': 'authorization required', 'checked_at': 89})
        for phase, expected in (('failed', 'failed'), ('cancelled', 'cancelled'), ('success', 'blocked')):
            atomic_json(self.request, {'phase': phase, 'updated_at': 90})
            self.assertEqual(host_status._installation(self.root, self.runtime, 100)['phase'], expected)
        atomic_json(self.request, {'phase': 'success', 'updated_at': 90,
                                   'verification': {'result': 'verified', 'approved_head': _HEAD}})
        self.assertEqual(host_status._installation(self.root, self.runtime, 100)['phase'], 'success')
        with patch.object(install_check.time, 'time', return_value=95):
            install_check.clear_episode()
        self.assertEqual(host_status._installation(self.root, self.runtime, 100)['phase'], 'success')
        current = host_status._installation(self.root, self.runtime, 200)
        self.assertEqual((current['state'], current['checked_at']), ('current', 95))
        atomic_json(self.check, {'event': 'authorization required', 'checked_at': 99})
        self.assertEqual(host_status._installation(self.root, self.runtime, 100)['phase'], 'authorization_required')
        atomic_json(self.check, {'event': 'authorization required', 'checked_at': 99,
                                 'changes': ['configuration-conflicts']})
        self.assertEqual(host_status._installation(self.root, self.runtime, 100)['phase'], 'blocked')
