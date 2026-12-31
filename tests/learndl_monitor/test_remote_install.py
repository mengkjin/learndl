"""Exercise the Project Console's remote Watchdog warning using local snapshots only."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from src.api.learndl_monitor.archive import remote_install as ui
from src.api.learndl_monitor.archive.host_summary import summary
from src.ops.remote_operations import terminal
from src.shared.artifact_config import Config

__all__ = []


class WatchdogWarningTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.config = Config(enabled=True, source_host='mac', state=root/'private', shared_root=root/'share')
        self.enterContext(patch.object(Config, 'load', return_value=self.config))
        self.enterContext(patch.object(ui, '_admin_mac', return_value=True))
        self.enterContext(patch.object(ui, '_retry_after', 0))
        self.launch = self.enterContext(patch.object(terminal, 'launch_install_terminal'))
        self.path = ui.host_directory(self.config.shared_root, ui.UPGRADE_HOST) / ui.FILENAME
        self.path.parent.mkdir(parents=True)
        self.now = time.time()
        self.target = {'revision': 'a' * 40, 'digest': 'b' * 64}
        self.write()

    def write(self, **changes):
        self.now += 0.1
        row = dict(self.target, phase='authorization_required', state='drift', checked_at=self.now,
                   change_count=2, changes=['learndl-watchdog.service', '/private/secret'])
        row.update(changes)
        self.path.write_text(json.dumps(dict(source_host=ui.UPGRADE_HOST, schema=1, generation=1,
                                             sampled_at=self.now, installation=row,
                                             git={'checkout': self.target['revision']})))

    def test_only_the_current_action_is_accepted_once(self):
        warning = ui.installation_warning(guest=False)
        assert warning
        action, = warning.solutions
        self.assertEqual((action.operation, action.target), ('remote_install', self.target))
        self.assertIn('learndl-watchdog.service', str(warning.payload()))
        self.assertNotIn('/private/secret', str(warning.payload()))
        for invalid in (dict(self.target, host='other'), dict(self.target, command='x'), {},
                        dict(self.target, digest='a'*64), dict(self.target, revision='changed')):
            with self.assertRaises(ValueError):
                ui.open_terminal(invalid)
        self.launch.assert_not_called()
        ui.open_terminal(self.target)
        with self.assertRaises(RuntimeError):
            ui.open_terminal(self.target)
        self.launch.assert_called_once_with(*self.target.values())

    def test_guests_and_other_machines(self):
        guest = ui.installation_warning(guest=True)
        assert guest
        self.assertFalse(guest.solutions)
        self.assertNotIn(self.target['digest'], str(guest.payload()))
        self.assertNotIn('learndl-watchdog.service', str(guest.payload()))
        visible = summary(self.config.shared_root, ui.UPGRADE_HOST, now=self.now, guest=True)
        assert visible
        self.assertEqual(set(visible['status']['installation']), {'state', 'checked_at'})
        with patch.object(ui, '_admin_mac', return_value=False):
            warning = ui.installation_warning(guest=False)
            assert warning
            self.assertFalse(warning.solutions)
            with self.assertRaises(PermissionError):
                ui.open_terminal(self.target)
        self.config.enabled = False
        self.assertIsNone(ui.installation_warning(guest=False))
        with self.assertRaises(PermissionError):
            ui.open_terminal(self.target)
        self.launch.assert_not_called()

    def test_recheck_at_click_suppresses_changed_stale_or_missing_evidence(self):
        self.assertTrue(ui.installation_warning(guest=False))
        with patch.object(ui.time, 'time', return_value=self.now + 61):
            warning = ui.installation_warning(guest=False)
            assert warning
            self.assertIn('Last sync', warning.title[1])
            self.assertFalse(warning.solutions)
            with self.assertRaises(ValueError):
                ui.open_terminal(self.target)
        for row in [dict(checked_at=self.now-181), dict(revision='d'*40), dict(digest=None),
                    dict(state='pending'), dict(phase='waiting'), dict(phase='failed')]:
            self.write(**row)
            warning = ui.installation_warning(guest=False)
            assert warning
            self.assertFalse(warning.solutions)
            with self.assertRaises(ValueError):
                ui.open_terminal(self.target)
        self.write()
        self.assertTrue(ui.installation_warning(guest=False))
        self.path.unlink()
        with self.assertRaises(ValueError):
            ui.open_terminal(self.target)
        self.launch.assert_not_called()

    def test_installation_receipts_and_expiring_success(self):
        for phase in ('registering', 'waiting', 'installing', 'failed', 'cancelled', 'blocked', 'success'):
            self.write(phase=phase, updated_at=self.now)
            warning = ui.installation_warning(guest=False)
            assert warning
            self.assertFalse(warning.solutions)
            self.assertEqual(warning.level == 'error', phase in ('blocked', 'failed'))
        with patch.object(ui.time, 'time', return_value=self.now + 91):
            self.assertIsNone(ui.installation_warning(guest=False))
        for phase in ('current', 'unknown'):
            self.write(phase=phase)
            self.assertIsNone(ui.installation_warning(guest=False))
