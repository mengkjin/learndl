"""Exercise console-initiated installation approval with simulated terminal and sudo."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import call, patch

from src.ops.scheduling import autofix_store, install_check, install_flow, installer, install_state
from src.ops.scheduling.maintenance_gate import MaintenanceBusy
from src.ops.scheduling.manual_pull import ManualPull
from src.proj import PATH

__all__ = ['AuthorizeInstallTest']


class AuthorizeInstallTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        control = root / 'control'
        control.mkdir()
        self.runtime = root / 'runtime'
        self.runtime.mkdir()
        self.config = root / 'automation'
        self.head = 'a' * 40
        self.differences = {'installed.json': {
            'action': 'publish_config', 'actual': {'priority': 5}, 'expected': {'priority': 10},
        }}
        self.digest = install_check.change_digest(install_state.render_changes(self.differences))
        self.args = ['installer', 'authorize-install', '--expected-head', self.head, '--expected-digest', self.digest]
        helper = Path(install_flow.__file__).with_name('install_privileged.py').resolve()
        self.baseline = {'head': self.head, 'files': {str(helper): hashlib.sha256(helper.read_bytes()).hexdigest()}}
        plan = dict(units={}, conflicts={}, global_conflicts=[], config={}, differences=self.differences,
                    impact={'mode': 'config', 'groups': [], 'reasons': []})
        self.enterContext(patch.object(PATH, 'main', root))
        self.enterContext(patch.object(sys, 'platform', 'linux'))
        self.enterContext(patch.object(os, 'getuid', return_value=1000))
        self.enterContext(patch.object(sys, 'argv', self.args))
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            self.enterContext(patch.object(stream, 'isatty', return_value=True))
        self.enterContext(patch('builtins.input', side_effect=AssertionError('Installer must not read input')))
        self.enterContext(patch.object(ManualPull, 'incoming_head', side_effect=AssertionError('No Git update')))
        self.enterContext(patch.object(ManualPull, 'run', side_effect=AssertionError('No pull')))
        self.enterContext(patch.object(installer, 'runtime_dir', return_value=self.runtime))
        self.enterContext(patch.object(install_flow, 'runtime_dir', return_value=self.runtime))
        self.enterContext(patch.object(autofix_store, 'state_dir', return_value=control))
        self.enterContext(patch.object(install_flow, 'state_dir', return_value=control))
        self.enterContext(patch.object(install_check, 'context', return_value={
            'host': 'server', 'config_dir': str(self.config)}))
        self.request = self.enterContext(patch.object(install_flow.requests, 'reconcile', return_value={}))
        self.load = self.enterContext(patch.object(install_flow, 'load_config', return_value={}))
        self.enterContext(patch.object(installer, 'build_plan', return_value=plan))
        self.enterContext(patch.object(installer, 'verify_ledgers'))
        self.baselines = self.enterContext(patch.object(install_flow, 'baseline', return_value=self.baseline))
        self.enterContext(patch.object(install_flow, 'initialize'))
        self.enterContext(patch.object(install_flow, 'check_business_tasks'))
        self.register = self.enterContext(patch.object(install_flow, 'register'))
        self.sudo = self.enterContext(patch.object(subprocess, 'run'))
        self.sudo.return_value.returncode = 0

    def test_authorizes_only_pinned_plan_with_inherited_terminal(self):
        with patch.object(install_flow.logger, 'info') as output:
            self.assertEqual(installer.main(), 0)
        self.load.assert_called_once_with(self.config, 'server')
        self.assertIn('Watchdog installation summary', output.call_args_list[1].args[0])
        self.assertEqual(self.sudo.call_args_list, [call(['sudo', '-k'], check=True), call(['sudo', '-v'])])
        self.register.assert_called_once()
        self.assertEqual(self.register.call_args.args[0]['baseline'], self.baseline)

    def test_invalid_arguments_and_noninteractive_sessions_fail_closed(self):
        for args in (self.args[:2], self.args[:-1] + ['x' * 64], self.args + ['--host', 'other'],
                     self.args + ['--config-dir', '/tmp'], ['installer', 'upgrade', *self.args[2:]]):
            with patch.object(sys, 'argv', args), patch.object(sys, 'stderr'), self.assertRaises(SystemExit):
                installer.main()
        with patch.object(sys.stdin, 'isatty', return_value=False), self.assertRaisesRegex(RuntimeError, 'terminal'):
            installer.main()
        self.load.assert_not_called()
        self.sudo.assert_not_called()
        self.register.assert_not_called()

    def test_rejects_changed_head_or_difference_and_concurrent_git(self):
        with installer.portalocker.Lock(str(self.runtime / 'git-worker.lock')), self.assertRaises(MaintenanceBusy):
            installer.main()
        with patch.object(sys, 'argv', [*self.args[:3], 'b' * 40, *self.args[4:]]), self.assertRaisesRegex(ValueError, 'HEAD'):
            installer.main()
        self.differences['installed.json']['expected'] = {'priority': 12}
        with self.assertRaisesRegex(ValueError, 'differences changed'):
            installer.main()
        self.sudo.assert_not_called()
        self.register.assert_not_called()

    def test_no_prompt_for_pending_or_current_installation_and_no_repair_bypass(self):
        self.request.return_value = {'phase': 'waiting'}
        self.assertEqual(installer.main(), 0)
        self.request.return_value = {'phase': 'repair_required'}
        self.assertEqual(installer.main(), 1)
        self.request.return_value = {}
        transaction = self.runtime / 'transaction.json'
        transaction.write_text('{"phase": "prepared"}')
        with self.assertRaisesRegex(ValueError, 'rollback'):
            installer.main()
        transaction.unlink()
        self.differences.clear()
        self.assertEqual(installer.main(), 0)
        self.sudo.assert_not_called()
        self.register.assert_not_called()

    def test_no_registration_on_auth_failure_or_drift_during_prompt(self):
        self.sudo.return_value.returncode = 1
        with self.assertRaisesRegex(RuntimeError, 'Could not authorize'):
            installer.main()
        self.sudo.return_value.returncode = 0
        self.baselines.side_effect = [self.baseline, dict(self.baseline, head='b' * 40)]
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            installer.main()
        self.register.assert_not_called()
