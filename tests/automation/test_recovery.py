"""Verify abnormal exits using isolated run stores and service observations."""
from __future__ import annotations

__all__ = [
    'require_candidate',
    'RecoveryTest',
    'CalendarServiceExitTest',
]

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import yaml

from src.ops.scheduling.worklists import version
from src.ops.scheduling.worklist_state import WorklistState
from src.ops.scheduling import idle_queue, idle_worklist as idle, recovery, run_notifications, run_store, runtime
from src.ops.scheduling.config import load_config
from src.ops.scheduling.installer import build_plan, validate_unit
from src.proj import PATH
from src.res.model.lifecycle import training_history
from src.res.model.config.schedule import ScheduleConfig


def require_candidate(store):
    request = idle.candidate(store)
    if not isinstance(request, dict):
        raise AssertionError('expected an idle candidate')
    return request


class CalendarServiceExitTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = run_store.RunStore(Path(directory) / 'runs.sqlite')
        self.run_id = 'calendar'
        self.unit = 'learndl-lane-daily_update.service'
        self.run_record = dict(id=self.run_id, calendar_service_unit=self.unit, boot_id='boot',
                               runner_pid=22, invocation_id='a' * 32, phase='running')
        self.properties = {'Id': self.unit, 'InvocationID': 'a' * 32, 'ExecMainPID': '22',
                           'ActiveState': 'inactive', 'SubState': 'dead', 'Result': 'success',
                           'ExecMainCode': str(os.CLD_EXITED), 'ExecMainStatus': '0',
                           'ExecMainExitTimestampMonotonic': '999000'}
        self.enterContext(patch.object(recovery, 'boot_id', return_value='boot'))

    def _show(self, changes: dict[str, str]) -> subprocess.CompletedProcess[str]:
        fields = self.properties | changes
        return subprocess.CompletedProcess(['systemctl', 'show'], 0, '\n'.join(f'{key}={value}' for key, value in fields.items()))

    def test_normal_service_exit_is_persisted_for_this_invocation(self):
        with patch.object(recovery.subprocess, 'run', return_value=self._show({})) as show:
            self.assertTrue(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))
            self.assertEqual(show.call_args.args[0][-1], self.unit)
        reopened = run_store.RunStore(self.store.path)
        observed = recovery.evidence(reopened, self.run_id)
        self.assertEqual(observed['calendar_service_exit']['InvocationID'], 'a' * 32)
        with patch.object(recovery.subprocess, 'run') as show:
            self.assertTrue(recovery.calendar_service_allows_skip(reopened, self.run_record, observed))
            self.assertFalse(recovery.calendar_service_allows_skip(reopened, dict(self.run_record, invocation_id='b' * 32), observed))
            show.assert_not_called()

    def test_stop_observer_preserves_receipt_across_the_next_invocation(self):
        from src.ops.scheduling.worker_bootstrap import calendar_stop_post

        self.store.put(self.run_record)
        env = {'INVOCATION_ID': 'a' * 32, 'SERVICE_RESULT': 'success', 'EXIT_CODE': 'exited', 'EXIT_STATUS': '0'}

        def next_invocation(*_args, **_kwargs):
            with patch.dict(os.environ, env):
                calendar_stop_post(self.store.path.parent, 'learndl-deferred.service', 'boot')
                self.assertNotIn('calendar_stop_post', recovery.evidence(self.store, self.run_id))
                calendar_stop_post(self.store.path.parent, self.unit, 'boot')
            return self._show({'InvocationID': 'b' * 32})

        with patch.object(recovery.subprocess, 'run', side_effect=next_invocation):
            self.assertTrue(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))
        reopened = run_store.RunStore(self.store.path)
        observed = recovery.evidence(reopened, self.run_id)
        with patch.object(recovery.subprocess, 'run') as show:
            self.assertTrue(recovery.calendar_service_allows_skip(reopened, self.run_record, observed))
            self.assertFalse(recovery.calendar_service_allows_skip(
                reopened, self.run_record, {'calendar_stop_post': dict(observed['calendar_stop_post'], service_exit_status='1')}))
            show.assert_not_called()

    def test_systemctl_timeout_rechecks_the_durable_stop_receipt(self):
        from src.ops.scheduling.worker_bootstrap import calendar_stop_post

        self.store.put(self.run_record)

        def finish_during_lookup(*_args, **_kwargs):
            with patch.dict(os.environ, dict(INVOCATION_ID='a' * 32, SERVICE_RESULT='success', EXIT_CODE='exited', EXIT_STATUS='0')):
                calendar_stop_post(self.store.path.parent, self.unit, 'boot')
            raise subprocess.TimeoutExpired('systemctl show', 2)

        with patch.object(recovery.subprocess, 'run', side_effect=finish_during_lookup):
            self.assertTrue(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))

    def test_unavailable_service_lookup_only_defers_for_a_bounded_interval(self):
        with (patch.object(recovery.subprocess, 'run', side_effect=subprocess.TimeoutExpired('systemctl show', 2)),
              patch.object(recovery.time, 'time', side_effect=[100., 219., 221.])):
            self.assertIsNone(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))
            observed = recovery.evidence(self.store, self.run_id)
            self.assertIsNone(recovery.calendar_service_allows_skip(self.store, self.run_record, observed))
            self.assertIs(recovery.calendar_service_allows_skip(self.store, self.run_record, observed), False)

    def test_service_signal_and_nonzero_exit_do_not_confirm_a_skip(self):
        for changes in ({'ExecMainCode': '2', 'ExecMainStatus': '15'},
                        {'ActiveState': 'failed', 'SubState': 'failed', 'Result': 'exit-code', 'ExecMainStatus': '1'}):
            with self.subTest(changes=changes), patch.object(recovery.subprocess, 'run', return_value=self._show(changes)):
                self.assertFalse(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))
                observed = recovery.evidence(self.store, self.run_id)
                self.assertEqual(observed['calendar_service_exit']['ExecMainStatus'], changes['ExecMainStatus'])

    def test_active_incomplete_or_other_service_invocations_do_not_prove_exit(self):
        for changes in ({'InvocationID': 'b' * 32}, {'Id': 'learndl-lane-weekly_update.service'}, {'ExecMainPID': '23'},
                        {'ActiveState': 'deactivating'}, {'ExecMainExitTimestampMonotonic': '0'}):
            with self.subTest(changes=changes), patch.object(recovery.subprocess, 'run', return_value=self._show(changes)):
                self.assertFalse(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))
                self.assertNotIn('calendar_service_exit', recovery.evidence(self.store, self.run_id))
        with patch.object(recovery.subprocess, 'run', side_effect=subprocess.TimeoutExpired('systemctl show', 2)):
            self.assertFalse(recovery.calendar_service_allows_skip(self.store, self.run_record, {}))

    def test_old_systemd_runs_without_invocation_do_not_fall_back_to_script_receipts(self):
        with patch.object(recovery.subprocess, 'run') as show:
            for run in (dict(self.run_record, invocation_id=None), dict(self.run_record, boot_id='previous'),
                        {'cgroup': f'/system.slice/{self.unit}'}, {'schedule_config': {'backend': 'systemd'}}):
                with self.subTest(run=run):
                    self.assertFalse(recovery.calendar_service_allows_skip(self.store, run, {}))
            self.assertTrue(recovery.calendar_service_allows_skip(self.store, {}, {}))
            show.assert_not_called()

    def test_actual_service_cgroup_identifies_direct_lane_and_deferred_launches(self):
        for unit in ('learndl-schedule-daily_update.service', self.unit, 'learndl-deferred.service'):
            self.assertEqual(recovery.calendar_service_unit(f'/system.slice/{unit}'), unit)
        self.assertIsNone(recovery.calendar_service_unit('/system.slice/learndl-aux-continuous_maintenance.service'))


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(PATH, 'lc_machine', self.root))
        self.enterContext(patch.object(run_store, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle_queue, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle.patch_admission, 'admission_reason', return_value=None))
        self.enterContext(patch.object(idle, 'idle_reason', return_value=None))
        self.enterContext(patch.object(idle_queue, 'settings', return_value={'enabled': True}))
        self.enterContext(patch.object(recovery, 'boot_id', return_value='boot'))
        self.enterContext(patch.object(recovery.psutil, 'virtual_memory', return_value=SimpleNamespace(total=100, available=50)))
        self.enterContext(patch.object(training_history, 'git', return_value='commit'))
        self.worklist = self.root / 'worklists' / 'main.yaml'
        self.worklist.parent.mkdir()
        self.worklist.write_text('fit: [first, second]\nresume: false\nforce: true\n')
        self.enterContext(patch.object(PATH, 'sched_worklists', self.worklist.parent))
        self.enterContext(patch('src.ops.scheduling.worklists.git_time', return_value=1))
        self.schedule = self.root / 'schedule.yaml'
        self.schedule.write_text('model.module: gru\n')
        self.enterContext(patch.object(ScheduleConfig, 'find_path', return_value=self.schedule))
        self.folder = self.root / 'model'
        self.folder.mkdir()
        self.store = run_store.RunStore()
        revisions = WorklistState.revisions('first')
        self.parent_run: dict[str, Any] = dict(id='parent', owner=idle_queue.OWNER, task='first', phase='error',
                        revisions=revisions, version=version(revisions), returncode=-9,
                        boot_id='boot', started_at=1, finished_at=100, pid=os.getpid(),
                        invocation_id='invocation', timeout_seconds=None, script_email_enabled=True)
        self.store.put(self.parent_run)
        recovery.record(self.store, self.parent_run['id'], service_result='oom-kill', model_path=str(self.folder))

    def test_exit_classification_does_not_infer_oom_from_signal(self):
        for code, reason in [(0, 'success'), (1, 'script_error'), (-11, 'native_crash'),
                             (-15, 'interrupted'), (-2, 'interrupted'), (-9, 'unknown_exit'), (None, 'unknown_exit')]:
            with self.subTest(code=code):
                recovery.record(self.store, 'parent', service_result='signal')
                self.assertEqual(recovery.exit_reason(self.store, dict(self.parent_run, returncode=code)), reason)
        recovery.record(self.store, 'parent', service_result='oom-kill')
        self.assertEqual(recovery.exit_reason(self.store, self.parent_run), 'oom')
        self.assertEqual(recovery.exit_reason(self.store, dict(self.parent_run, term_at=20)), 'watchdog_timeout')
        self.assertEqual(recovery.exit_reason(self.store, dict(self.parent_run, boot_id='previous')), 'reboot')
        for outcome in ('error', 'success', 'interrupted'):
            recovery.record(self.store, 'parent', script_outcome=outcome)
            self.assertEqual(recovery.exit_reason(self.store, self.parent_run), 'script_error' if outcome == 'error' else outcome)

    def test_stop_post_matches_exact_invocation_and_survives_store_reopen(self):
        recovery.record(self.store, 'parent', service_result='signal')
        with patch.dict(os.environ, INVOCATION_ID='old', SERVICE_RESULT='oom-kill'):
            recovery.stop_post(self.store)
        self.assertEqual(recovery.evidence(self.store, 'parent')['service_result'], 'signal')
        with patch.dict(os.environ, INVOCATION_ID='invocation', SERVICE_RESULT='oom-kill'):
            recovery.stop_post(self.store)
        restarted = run_store.RunStore(self.store.path)
        self.assertEqual(recovery.exit_reason(restarted, self.parent_run), 'oom')
        self.assertEqual(recovery.evidence(restarted, 'parent')['service_result'], 'oom-kill')
        self.assertEqual(recovery.exit_reason(restarted, dict(self.parent_run, returncode=-15)), 'interrupted')
        self.assertEqual(recovery.exit_reason(restarted, dict(self.parent_run, returncode=-15, term_at=20)), 'watchdog_timeout')

    def test_policy_cooldown_limit_disabled_and_memory_gate(self):
        self.assertEqual(recovery.recovery_plan(self.store, self.parent_run, {}, now=999)['recovery_status'], 'cooldown')
        self.assertTrue(recovery.recovery_plan(self.store, self.parent_run, {}, now=1000)['retry'])
        self.assertFalse(recovery.recovery_plan(self.store, dict(self.parent_run, retry_index=3), {}, now=1000)['retry'])
        self.assertFalse(recovery.recovery_plan(self.store, self.parent_run, {'recovery_enabled': False}, now=1000)['retry'])
        with patch.object(recovery.psutil, 'virtual_memory', return_value=SimpleNamespace(total=100, available=19)):
            self.assertEqual(recovery.recovery_plan(self.store, self.parent_run, {}, now=1000)['recovery_status'], 'system memory busy')
        self.folder.rmdir()
        self.assertTrue(recovery.recovery_plan(self.store, self.parent_run, {}, now=1000)['retry'])

    def test_existing_retry_deadline_survives_parameter_publication(self):
        attempt = self.parent_run
        result = recovery.recovery_plan(self.store, attempt, {'recovery_delay_seconds': 900}, now=200)
        self.assertEqual(result['retry_not_before'], 1000)
        recovery.record(self.store, attempt['id'], recovery=result)
        changed = recovery.recovery_plan(self.store, attempt, {'recovery_delay_seconds': 10}, now=200)
        self.assertFalse(changed['retry'])
        self.assertEqual(changed['retry_not_before'], 1000)

    def test_abnormal_exit_recovers_without_oom_evidence(self):
        recovery.record(self.store, 'parent', service_result='signal')
        for code, boot, expected in [(-9, 'boot', 'unknown_exit'), (None, 'boot', 'unknown_exit'),
                                     (-11, 'boot', 'native_crash'), (None, 'old', 'reboot')]:
            with self.subTest(code=code, boot=boot):
                run = dict(self.parent_run, returncode=code, boot_id=boot)
                self.store.put(run)
                plan = recovery.recovery_plan(self.store, run, {}, now=1000)
                self.assertEqual(plan['exit_reason'], expected)
                self.assertTrue(plan['retry'])
                request = dict(require_candidate(self.store), pid=os.getpid())
                self.assertIsNone(recovery.validate_recovery_request(self.store, request, 'first', run['version']))

    def test_ctrl_c_sigterm_and_normal_outcomes_never_retry_even_after_reboot(self):
        for code in (-2, -15, 130, 143, 1, 0):
            for boot in ('boot', 'old'):
                with self.subTest(code=code, boot=boot):
                    run = dict(self.parent_run, returncode=code, boot_id=boot)
                    self.assertFalse(recovery.recovery_plan(self.store, run, {}, now=1000)['retry'])
        for exit_code, status in [('killed', 'TERM'), ('killed', 'INT'), ('exited', '130'), ('exited', '143')]:
            recovery.record(self.store, 'parent', service_exit_code=exit_code, service_exit_status=status)
            run = dict(self.parent_run, returncode=None, boot_id='old')
            self.assertEqual(recovery.exit_reason(self.store, run), 'interrupted')
            self.assertFalse(recovery.recovery_plan(self.store, run, {}, now=1000)['retry'])

    def test_stop_observer_cancels_queued_retry_before_launch(self):
        recovery.record(self.store, 'parent', service_result='signal')
        idle.dispatch({'enabled': True}, self.store)
        with patch.dict(os.environ, INVOCATION_ID='invocation', SERVICE_RESULT='signal',
                        EXIT_CODE='killed', EXIT_STATUS='TERM'):
            recovery.stop_post(self.store)
        with patch.object(idle, '_launch') as launch:
            idle.worker()
            launch.assert_not_called()

    def test_cli_installer_apply_uses_unified_installation(self):
        from src.api.cli.app import ManageTaskSchedules
        from src.ops.launcher import launch_command

        with patch('src.api.cli.app.subprocess.run', return_value=SimpleNamespace(returncode=0)) as command:
            ManageTaskSchedules(action='apply').run()
        command.assert_called_once_with(['bash', str(PATH.runs / 'install_schedules.sh'), 'apply'],
                                        cwd=PATH.main, check=False)
        self.assertEqual(launch_command(PATH.main, 'install-schedules', ['apply'])[1:],
                         ['-m', 'src.ops.scheduling.installer', 'apply'])
        config = load_config(PATH.main / 'configs/automation', 'mengkjin-server')
        plan = build_plan(config, PATH.main, Path(sys.executable))
        self.assertTrue(plan['config']['watchdog']['jobs']['idle_worklist']['recovery_enabled'])
        self.assertIn('ExecStopPost=', plan['units']['learndl-idle-worklist.service'])

    def test_latest_attempt_recovery_then_error_blocks_older_oom(self):
        request = require_candidate(self.store)
        self.assertEqual(request['parent_run_id'], 'parent')
        self.assertNotIn('resume_model_path', request)
        self.assertEqual(request['retry_index'], 1)
        failed = dict(request, id='retry', owner=idle_queue.OWNER, phase='error', returncode=1, finished_at=100)
        self.store.put(failed)
        self.assertEqual(require_candidate(self.store)['task'], 'second')
        failed.update(phase='complete', returncode=0)
        self.store.put(failed)
        WorklistState('first').save(status='success', model_path=str(self.folder), revisions=request['revisions'])
        self.assertEqual(require_candidate(self.store)['task'], 'second')

    def test_cooling_schedule_does_not_block_other_work(self):
        self.parent_run['finished_at'] = recovery.time.time()
        self.store.put(self.parent_run)
        self.assertEqual(require_candidate(self.store)['task'], 'second')

    def test_three_retries_then_stop_and_new_version_is_fresh(self):
        for number in range(1, 4):
            request = require_candidate(self.store)
            self.assertEqual(request['retry_index'], number)
            request.update(id=f'retry-{number}', owner=idle_queue.OWNER, phase='error', returncode=-9,
                           finished_at=100, boot_id='boot')
            self.store.put(request)
            recovery.record(self.store, request['id'], service_result='oom-kill', model_path=str(self.folder))
        self.assertEqual(require_candidate(self.store)['task'], 'second')
        self.worklist.write_text(self.worklist.read_text() + '# new version\n')
        fresh = require_candidate(self.store)
        self.assertEqual(fresh['task'], 'first')
        self.assertNotIn('parent_run_id', fresh)

    def test_worker_rechecks_recovery_and_does_not_duplicate_queue(self):
        idle.dispatch({'enabled': True}, self.store)
        self.assertEqual(idle.dispatch({'enabled': True}, self.store)['idle_worklist'], 'queued or active')
        with patch.object(idle, '_launch', return_value=0) as launch:
            recovery.record(self.store, 'parent', script_outcome='error')
            idle.worker()
            launch.assert_not_called()

    def test_worker_rechecks_memory_and_configuration_after_queueing(self):
        idle.dispatch({'enabled': True}, self.store)
        with patch.object(recovery.psutil, 'virtual_memory', return_value=SimpleNamespace(total=100, available=10)), \
             patch.object(idle, '_launch') as launch:
            idle.worker()
            launch.assert_not_called()
        idle.dispatch({'enabled': True}, self.store)
        self.worklist.write_text(self.worklist.read_text() + '# changed\n')
        with patch.object(idle, '_launch') as launch:
            idle.worker()
            launch.assert_not_called()

    def test_removed_audit_directory_does_not_block_recovery(self):
        self.assertEqual(require_candidate(self.store)['task'], 'first')
        self.folder.rmdir()
        self.assertEqual(require_candidate(self.store)['task'], 'first')
        idle.candidate(self.store)
        with self.store.connect() as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM events WHERE id LIKE '%:recovery_blocked'").fetchone()[0], 0)

    def test_outcome_persisted_before_smtp_exception(self):
        from datetime import datetime
        from src.ops.tasks.autorun import AutoRunTask
        from src.proj.util.web.emailer import Email
        task = SimpleNamespace(email=True, kwargs={}, execution_status='Error', task_name='schedule',
                               time_str='now', source='py', task_full_name='schedule',
                               init_time=datetime.now(), end_time=datetime.now(), status='Error',
                               error_message='setup error', exit_message='', exit_files=[])
        with patch.dict(os.environ, LEARNDL_MANAGED_RUN='parent'), \
             patch.object(Email, 'send', side_effect=OSError('SMTP unavailable')):
            with self.assertRaises(OSError):
                AutoRunTask.send_email(cast(AutoRunTask, task))
        self.assertEqual(recovery.exit_reason(self.store, self.parent_run), 'script_error')
        self.assertFalse(recovery.recovery_plan(self.store, self.parent_run, {})['retry'])

    def test_recovery_options_reject_invalid_types_and_bounds(self):
        directory = self.root / 'config'
        shutil.copytree(PATH.main / 'configs/automation', directory)
        path = directory / 'maintenance.yaml'
        original = yaml.safe_load(path.read_text())
        for key, value in [('recovery_enabled', 'yes'), ('recovery_max_retries', -1),
                           ('recovery_max_retries', True), ('recovery_delay_seconds', 0),
                           ('recovery_min_available_memory_percent', 101)]:
            with self.subTest(key=key, value=value):
                config = yaml.safe_load(yaml.safe_dump(original))
                config['watchdog']['jobs']['idle_worklist'][key] = value
                path.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError):
                    load_config(directory, 'mengkjin-server')

    def test_recovery_identity_validated_without_directory_binding(self):
        request = dict(require_candidate(self.store), pid=os.getpid())
        self.assertIsNone(recovery.validate_recovery_request(self.store, request, 'first', self.parent_run['version']))
        with self.assertRaises(RuntimeError):
            recovery.validate_recovery_request(self.store, dict(request, pid=-1), 'first', self.parent_run['version'])
        self.folder.rmdir()
        recovery.validate_recovery_request(self.store, request, 'first', self.parent_run['version'])

    def test_progress_outcome_is_durable_without_email(self):
        recovery.child_progress('parent', dict(run_id='training', status='failed', model_path=str(self.folder)), self.store)
        # A stale launcher snapshot must not erase the independently persisted error.
        self.store.put(self.parent_run)
        self.assertEqual(recovery.exit_reason(self.store, self.parent_run), 'script_error')

    def test_error_mail_includes_recovery_reason_and_deduplicates(self):
        runtime.finish_idle_event(self.store, self.parent_run, 'abnormal exit')
        sender = Mock(return_value=True)
        with patch('src.ops.tasks.task.TaskDatabase'):
            run_notifications.deliver_timeout_events(sender, self.store)
            run_notifications.deliver_timeout_events(sender, self.store)
        sender.assert_called_once()
        self.assertIn('"exit_reason": "oom"', sender.call_args.args[1])
        self.assertIn('"retry_index": 1', sender.call_args.args[1])

    def test_installer_stop_observer_is_fixed_and_old_units_remain_valid(self):
        config = load_config(PATH.main / 'configs/automation', 'mengkjin-server')
        plan = build_plan(config, PATH.main, Path(sys.executable))
        name = 'learndl-idle-worklist.service'
        unit = plan['units'][name]
        self.assertIn('ExecStopPost=', unit)
        self.assertIn('src.ops.scheduling.recovery', unit)
        validate_unit(name, unit)
        validate_unit(name, '\n'.join(line for line in unit.splitlines() if not line.startswith('ExecStopPost=')))
        with self.assertRaises(ValueError):
            validate_unit(name, unit.replace('src.ops.scheduling.recovery', 'evil.module'))
        with self.assertRaises(ValueError):
            validate_unit(name, unit + 'ExecStopPost=/bin/true\n')
        for name in ('learndl-deferred.service', 'learndl-schedule-daily_update.service', 'learndl-lane-daily_update.service'):
            with self.subTest(name=name):
                unit = plan['units'][name]
                self.assertIn(f'"calendar-stop" "{name}"', unit)
                validate_unit(name, unit)
                validate_unit(name, '\n'.join(line for line in unit.splitlines() if not line.startswith('ExecStopPost=')))
                with self.assertRaises(ValueError):
                    validate_unit(name, unit.replace(f'"{name}"', '"learndl-other.service"'))
