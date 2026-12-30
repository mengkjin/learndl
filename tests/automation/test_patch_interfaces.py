"""Regression cases for version-patch diagnostics and interface lifecycle."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from typing import cast
from unittest.mock import Mock, patch

from src.ops import cli_recovery, monitor_lock, patch_diagnostics, patch_services
from src.ops.scheduling import upgrade_mail_store, upgrade_notifications
from src.ops.version_patch import AttemptRecord
from src.shared.file_ops import atomic_json


class PatchDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.log = self.root / 'patch.log'
        self.backup = self.root / 'backup'
        self.attempt = cast(AttemptRecord, dict(id='attempt', patch='0.7.2/001', commit_hash='head', host='host',
                            attempt=1, status='failed', error='Patch process exited with status 1',
                            log_path=str(self.log)))

    def test_report_precedes_generic_traceback_and_mail_retries(self):
        self.log.write_text('Version patch step: apply\nValueError: see report\n')
        atomic_json(self.backup / 'experiment-results.json', {'moves': [
            dict(state='blocked', error='Different files', source='old', target='new'),
            dict(state='blocked', error='Open files', source='other', target='other-new'),
        ]})
        summary = patch_diagnostics.failure_summary(self.attempt, persist=True)
        self.assertEqual((summary['step'], summary['error'], summary['blocked_count']), ('apply', 'Different files', 2))
        self.assertEqual(json.loads((self.root / 'failure.json').read_text()), summary)

        sender = Mock(side_effect=[False, True])
        with patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.root):
            upgrade_notifications.queue_version_failure(self.attempt)
            upgrade_notifications.queue_version_failure(self.attempt)
            self.assertEqual(upgrade_mail_store.version_failure_mail_status('attempt'), 'queued')
            self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
            self.assertEqual(upgrade_mail_store.version_failure_mail_status('attempt'), 'waiting for retry')
            self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
            self.assertEqual(upgrade_mail_store.version_failure_mail_status('attempt'), 'SMTP accepted')
            self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(sender.call_count, 2)
        for delivery in sender.call_args_list:
            self.assertIn('Different files', delivery.args[1])
            self.assertIn('source: old', delivery.args[1])
            self.assertEqual(delivery.kwargs['delivery_id'], 'git-update:version-attempt:with-log-v1')
            self.assertEqual(delivery.kwargs['attachments'], [str(self.log)])
            from src.proj.util.web.emailer import Email

            with patch.object(Email, 'sender', 'sender@example.invalid'):
                message = Email.message(*delivery.args, attachments=delivery.kwargs['attachments'],
                                        recipient='test@example.invalid')
            attachments = [part for part in message.walk() if part.get_filename()]
            self.assertEqual([part.get_filename() for part in attachments], ['patch.log'])
            self.assertEqual(attachments[0].get_payload(decode=True), self.log.read_bytes())

    def test_log_fallback_before_first_report(self):
        self.log.write_text('Version patch step: verify\nAssertionError: missing migrated output\n')
        result = patch_diagnostics.failure_summary(self.attempt)
        self.assertEqual(result['step'], 'verify')
        self.assertEqual(result['error'], 'AssertionError: missing migrated output')

    def test_failed_probe_reports_uncertainty(self):
        with patch.object(patch_diagnostics.subprocess, 'run', side_effect=FileNotFoundError('lsof')):
            with self.assertRaisesRegex(RuntimeError, 'Could not check open files'):
                patch_diagnostics.check_open_files(self.root)
        probe = subprocess.CompletedProcess([], 1, '', 'permission denied')
        with patch.object(patch_diagnostics.subprocess, 'run', return_value=probe):
            with self.assertRaisesRegex(RuntimeError, 'permission denied'):
                patch_diagnostics.check_open_files(self.root)

    def test_desktop_warnings_cannot_hide_open_files_or_probe_errors(self):
        unrelated = ("lsof: WARNING: can't stat() fuse.portal file system /root/.cache/doc\n"
                     "  Output information may be incomplete.\n")
        for name, probe, message in (
            ('open', subprocess.CompletedProcess([], 0, f'p42\ncpython\nn{self.log}\n', unrelated), 'PID 42'),
            ('error', subprocess.CompletedProcess([], 1, '', unrelated + 'lsof: permission denied\n'), 'permission denied'),
            ('parent', subprocess.CompletedProcess([], 1, '', unrelated.replace('/root/.cache/doc', str(self.root.parent))),
             'Could not check open files'),
            ('child', subprocess.CompletedProcess([], 1, '', unrelated.replace('/root/.cache/doc', str(self.root / 'mounted'))),
             'Could not check open files'),
            ('exit', subprocess.CompletedProcess([], 2, '', unrelated), 'lsof exited 2'),
        ):
            with self.subTest(name=name), patch.object(patch_diagnostics.subprocess, 'run', return_value=probe):
                with self.assertRaisesRegex(RuntimeError, message):
                    patch_diagnostics.check_open_files(self.root)

    @unittest.skipUnless(shutil.which('lsof'), 'lsof required')
    def test_probe_identifies_actual_open_file(self):
        with self.log.open('w'):
            with self.assertRaisesRegex(RuntimeError, r'Open files at .*PID \d+'):
                patch_diagnostics.check_open_files(self.log)
        patch_diagnostics.check_open_files(self.log)

class InterfaceLifecycleTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.services = patch_services.PatchServices(self.root, self.root / 'runtime')
        self.services.manager = Mock()
        self.instances = Mock()
        self.services.instances = self.instances
        self.services.manager.discover.return_value = []
        self.source = self.root / 'old.zip'
        self.target = self.root / 'new.zip'
        self.target.touch()
        self.instances.state = self.services.state / 'experiments'
        self.instances.discover.return_value = []
        self.instances.start_for_maintenance.return_value = {'url': 'ready'}
        dashboard = dict(pid=40, created=2, kind='optuna', source='old-cache', archive_source=str(self.source), port=8081)
        self.snapshot = dict(phase='migrating', restored=[], mappings={},
                             services={key: dict(pid=pid, created=1, port=port)
                                       for key, pid, port in [('tasks', 11, 8502), ('experiments', 12, 8505), ('console', 13, 8500)]},
                             experiments=[dashboard])
        atomic_json(self.services.journal, self.snapshot)
        self.console = self.enterContext(patch.object(self.services, '_start_console'))
        self.patch_console = self.enterContext(patch.object(self.services, '_console', return_value={}))

    def test_new_recovery_process_uses_original_journal_without_loading_ui(self):
        self.snapshot['mappings'] = {str(self.source): str(self.target)}
        atomic_json(self.services.journal, self.snapshot)
        # A fresh interpreter must recover a journal even if the controller cannot import its UI.
        subprocess.run([sys.executable, '-B', '-c', """
from pathlib import Path
import sys
from unittest.mock import patch
from src.ops.patch_services import PatchServices

root = Path(sys.argv[1])
services = PatchServices(root, root / 'runtime')
workers, dashboards = services._monitor()
assert workers.state == services.state and dashboards.state == services.state / 'experiments'
assert workers.root == dashboards.root == root
with (patch.object(services, '_start_console') as start_console,
      patch.object(workers, 'discover', return_value=[]),
      patch.object(workers, 'start') as start,
      patch.object(dashboards, 'discover', return_value=[]),
      patch.object(dashboards, '_act', return_value={'url': 'ready'}) as launch,
      patch('subprocess.Popen', side_effect=AssertionError('Unexpected process launch'))):
    result = services.restore(ready=True)
assert not result['errors'], result
assert result['restored'] == ['console', 'tasks', 'experiments', 'optuna:40']
start_console.assert_called_once_with(8500)
start.assert_any_call('tasks', port=8502)
start.assert_any_call('experiments', port=8505)
launch.assert_called_once_with({'action': 'start', 'kind': 'optuna', 'source': str(root / 'new.zip')},
                               preferred_port=8081)
assert not any(name == 'src.api' or name.startswith('src.api.') for name in sys.modules)
""", str(self.root)], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)
        self.assertFalse(self.services.journal.exists())

    def test_worker_health_does_not_override_a_reused_pid(self):
        recovery = patch_services.PatchServices(self.root, self.root / 'runtime')
        workers, _ = recovery._monitor()
        record = workers.state / 'tasks.json'
        atomic_json(record, {'pid': 11, 'created': 1, 'port': 8502})
        process = Mock(pid=11, info={'create_time': 2})
        process.create_time.return_value = 2
        process.net_connections.return_value = []
        process.cmdline.return_value = []
        with (patch.object(workers, 'discover', return_value=[process]),
              patch.object(workers, 'start') as start, patch('src.ops.monitor_services.open_loopback') as probe):
            with self.assertRaisesRegex(RuntimeError, 'unregistered'):
                recovery._restore_service('tasks', {'pid': 11, 'created': 1, 'port': 8502})
            probe.assert_not_called()
            atomic_json(record, {'pid': 11, 'created': 2, 'port': 18502})
            recovery._restore_service('tasks', {'pid': 11, 'created': 1, 'port': 8502})
            probe.assert_called_once_with('http://127.0.0.1:18502/health', timeout=1)
            start.assert_not_called()

    def test_failure_diagnostics_and_restart_from_original_journal(self):
        with self.assertRaisesRegex(ValueError, 'paused'):
            with monitor_lock.interface_operation(self.services.state, key='experiments'):
                self.fail('launch should be paused')
        blocked = self.services.restore(ready=False)
        self.assertEqual(blocked.get('restored'), ['console', 'tasks'])
        self.assertFalse(monitor_lock.interfaces_paused(self.root, 'tasks'))
        self.assertTrue(monitor_lock.interfaces_paused(self.root, 'experiments'))
        backup = self.root / 'backup'
        atomic_json(backup / 'experiment-results.json', {'moves': [
            dict(state='migrated', source=str(self.source), target=str(self.target)),
        ]})
        self.services.collect_paths(backup)
        finished = self.services.restore(ready=True)
        self.assertEqual(finished.get('restored'), ['console', 'tasks', 'experiments', 'optuna:40'])
        self.instances.start_for_maintenance.assert_called_once_with('optuna', str(self.target), port=8081)
        self.assertFalse(self.services.journal.exists())

    def test_live_dashboard_path_update_without_a_recovery_journal(self):
        self.services.journal.unlink()
        record_path = self.instances.state / '40.json'
        original = self.snapshot['experiments'][0]
        assert isinstance(original, dict)
        atomic_json(record_path, original)
        backup = self.root / 'backup'
        atomic_json(backup / 'experiment-results.json', {'moves': [
            dict(state='migrated', source=str(self.source), target=str(self.target)),
        ]})

        services = patch_services.PatchServices(self.root, self.root / 'runtime')
        services.collect_paths(backup)
        self.assertEqual(json.loads(record_path.read_text()), dict(original, archive_source=str(self.target)))
        self.assertFalse(services.journal.exists())

    def test_service_start_failure_is_retryable_without_another_migration(self):
        self.source.touch()
        self.console.side_effect = [RuntimeError('port is busy'), None]
        failed = self.services.restore(ready=True)
        self.assertIn('port is busy', failed.get('errors', {}).get('console', ''))
        restored = self.services.restore(ready=True)
        self.assertFalse(restored.get('errors'))
        self.instances.start_for_maintenance.assert_called_once()
        self.assertFalse(self.services.journal.exists())

    def test_ready_journal_reconciliation_retries_transient_recovery(self):
        self.source.touch()
        self.console.side_effect = [RuntimeError('port is busy'), None]
        self.services.restore(ready=True)
        self.assertTrue(self.services.reconcile_needed())
        restarted = patch_services.PatchServices(self.root, self.root / 'runtime')
        self.assertTrue(restarted.reconcile_needed())
        self.services.restore(ready=True)
        self.assertFalse(self.services.journal.exists())
        self.assertFalse(patch_services.PatchServices(self.root, self.root / 'runtime').reconcile_needed())

    def test_desktop_recovery_does_not_restart_cli_during_migration(self):
        path = self.services.cli_path
        atomic_json(path, {'root': str(self.root), 'desired': True})
        with patch.object(cli_recovery.sys, 'platform', 'linux'), patch.object(cli_recovery, 'dispatch') as dispatch:
            self.assertEqual(cli_recovery.tick(path)['status'], 'version-maintenance')
            dispatch.assert_not_called()
