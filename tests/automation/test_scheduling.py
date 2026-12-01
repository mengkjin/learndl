"""Tests for schedule configuration, timeouts, installation, and task execution."""
from __future__ import annotations

__all__ = [
    'ROOT',
    'ScheduleConfigTest',
    'TimeoutTest',
    'InstallerTransactionTest',
    'RunnerTest',
]

import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import psutil

from src.automation.scheduling.config import EntrypointError, duration, load_config, resolve_entrypoint, schedule_slots
from src.automation import version_patch
from src.automation.scheduling.installer import apply_plan, build_plan, command, cron_coverage, external_cron, service, validate_unit
from src.automation.scheduling.maintenance_gate import MaintenanceBusy
from src.automation.scheduling.runtime import RunStore, inspect_timeouts, members
from src.automation.watchdog import default_jobs


ROOT = Path(__file__).resolve().parents[2]


class ScheduleConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / 'configs/automation', 'mengkjin-server')

    def test_timeouts_and_registry(self):
        self.assertEqual(self.config['tasks']['daily_update']['timeout_seconds'], 43200)
        self.assertEqual(self.config['tasks']['weekly_update']['timeout_seconds'], 259200)
        self.assertIsNone(duration(None))
        for value in ('0h', '-1s', 'abc', 100):
            with self.assertRaises(ValueError):
                duration(value)
        self.assertEqual(default_jobs({'jobs': {}}), ())
        old = {'jobs': {'task_lifecycle': {'enabled': True, 'interval_seconds': 60}}}
        self.assertEqual([job.name for job in default_jobs(old)], ['email_outbox', 'task_lifecycle', 'cli_recovery'])
        self.assertEqual(default_jobs({'jobs': {'cli_recovery': {'enabled': False}, 'email_outbox': {'enabled': False}}}), ())

    def test_autorun_numbers_can_change_without_changing_the_entrypoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / 'scripts/1_autorun'
            directory.mkdir(parents=True)
            script = directory / 'weekly_update.py'
            script.touch()
            self.assertEqual(resolve_entrypoint('weekly_update', root), script)
            numbered = script.rename(directory / '012_weekly_update.py')
            self.assertEqual(resolve_entrypoint('weekly_update', root), numbered)
            script.touch()
            with self.assertRaisesRegex(EntrypointError, r'Ambiguous.*012_weekly_update.py, weekly_update.py'):
                resolve_entrypoint('weekly_update', root)
            numbered.unlink()
            script.rename(directory / 'weekly_update_backup.py')
            (directory / '.2_weekly_update.py').touch()
            with self.assertRaisesRegex(EntrypointError, 'Missing script for .weekly_update'):
                resolve_entrypoint('weekly_update', root)

    def test_installer_rejects_a_missing_registered_script(self):
        with tempfile.TemporaryDirectory() as temp:
            config = dict(self.config, tasks={'weekly_update': self.config['tasks']['weekly_update']})
            with self.assertRaisesRegex(EntrypointError, 'Missing script for .weekly_update'):
                build_plan(config, '', Path(temp), Path(sys.executable), 'Asia/Shanghai')
        old = f'0 6 * * 6 python {ROOT}/scripts/1_autorun/327_weekly_update.py'
        self.assertIn('weekly_update', cron_coverage(old, self.config, ROOT, 'Asia/Shanghai')[1])

    def test_nightly_maintenance_replaces_the_independent_nine_pm_timer(self):
        plan = build_plan(self.config, '', ROOT, Path(sys.executable), 'Asia/Shanghai')
        task = 'nightly_maintenance'
        self.assertEqual(plan['units'][f'learndl-schedule-{task}.timer'].count('21:00:00 Asia/Shanghai'), 7)
        self.assertEqual(self.config['tasks'][task]['channel'], 'independent')
        self.assertEqual(self.config['tasks'][task]['lock_group'], 'rcquant_sec_backfill')
        self.assertIsNone(self.config['tasks'][task]['timeout_seconds'])
        self.assertNotIn('learndl-schedule-rcquant_sec_none.timer', plan['units'])

    def test_production_update_is_installed_at_midnight_plus_ten(self):
        plan = build_plan(self.config, '', ROOT, Path(sys.executable), 'Asia/Shanghai')
        task = 'production_model_update'
        timer = plan['units'][f'learndl-schedule-{task}.timer']
        self.assertEqual(timer.count('00:10:00 Asia/Shanghai'), 7)
        self.assertIn(f'learndl-lane-{task}.service', plan['units'])
        for name in ('daily_update', 'daily_update_force', task):
            self.assertEqual(self.config['tasks'][name]['lock_group'], 'daily_update')
            self.assertEqual(self.config['tasks'][name]['overlap'], 'wait')

    def test_backfill_is_manual_only(self):
        self.assertEqual(self.config['tasks']['rcquant_sec_backfill']['args'], ['--max_days', 'none'])
        self.assertTrue(self.config['tasks']['rcquant_sec_backfill']['enabled'])
        self.assertFalse(any(s['task'] == 'rcquant_sec_backfill' for s in self.config['schedules'].values()))
        for backend in ('systemd', 'cron'):
            config = copy.deepcopy(self.config)
            config['tasks']['rcquant_sec_backfill']['backend'] = backend
            plan = build_plan(config, '', ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')
            self.assertEqual(plan['report']['rcquant_sec_backfill']['managed_slots'], 0)
            self.assertFalse(any('rcquant_sec_backfill' in unit for unit in plan['units']))
            self.assertNotIn('rcquant_sec_backfill', plan['cron'])

    def test_partial_cron_comment_and_restore(self):
        line = f'30 18 * * * /bin/bash {ROOT}/runs/daily_update.sh\n'
        plan = build_plan(self.config, line, ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')
        self.assertEqual(plan['report']['daily_update']['cron_preserved'], 7)
        self.assertEqual(plan['report']['daily_update']['managed_slots'], 28)
        self.assertNotIn('18:30:00', plan['units']['learndl-schedule-daily_update.timer'])
        commented = build_plan(self.config, '# ' + line, ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')
        self.assertEqual(commented['report']['daily_update']['managed_slots'], 35)
        self.assertIn('18:30:00', commented['units']['learndl-schedule-daily_update.timer'])

    def test_force_arguments_and_multiple_times(self):
        lines = f'30 18,20 * * * /bin/bash {ROOT}/runs/daily_update.sh\n0 8 * * * /bin/bash {ROOT}/runs/daily_update.sh --forfeit_if_done=False\n'
        coverage, conflicts, _ = cron_coverage(lines, self.config, ROOT, 'Asia/Shanghai')
        self.assertFalse(conflicts)
        self.assertEqual(len(coverage['daily_update']), 14)
        self.assertEqual(len(coverage['daily_update_force']), 7)

    def test_external_cron_preserved_and_ambiguous_project_blocked(self):
        line = '0 20 * * * /home/user/bin/check_onedrive.sh\n'
        plan = build_plan(self.config, line, ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')
        self.assertTrue(plan['cron'].startswith(line))
        self.assertFalse(plan['conflicts'])
        bad = f'0 8 * * * /bin/bash {ROOT}/runs/daily_update.sh && touch /tmp/test\n'
        self.assertTrue(build_plan(self.config, bad, ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')['conflicts'])

    def test_duplicate_and_timezone_conflicts(self):
        line = f'30 18 * * * /bin/bash {ROOT}/runs/daily_update.sh\n'
        self.assertTrue(cron_coverage(line * 2, self.config, ROOT, 'Asia/Shanghai')[1])
        self.assertTrue(cron_coverage(line, self.config, ROOT, 'UTC')[1])

    def test_managed_cron_does_not_cover_itself(self):
        config = copy.deepcopy(self.config)
        config['default_backend'] = 'cron'
        for task in config['tasks'].values():
            task['backend'] = 'cron'
        plan = build_plan(config, '# external\n', ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')
        repeated = build_plan(config, plan['cron'], ROOT, Path('/venv/bin/python'), 'Asia/Shanghai')
        self.assertEqual(plan['cron'], repeated['cron'])
        self.assertEqual(external_cron(plan['cron']), '# external\n')

    def test_invalid_calendar(self):
        for schedule in ({'times': ['25:00']}, {'every_minutes': 0}, {'every_minutes': 7}):
            with self.assertRaises(ValueError):
                schedule_slots(schedule)

    def test_manifest_cannot_install_privileged_or_injected_service(self):
        valid = service(ROOT, Path(sys.executable), 'src.automation.scheduling.runner', ['run', 'daily_update'])
        validate_unit('learndl-schedule-daily_update.service', valid)
        for changed in (valid + 'ExecStartPre=/bin/evil\n',
                        valid.replace('After=network-online.target', 'After=poweroff.target'),
                        valid.replace('NoNewPrivileges=true', 'NoNewPrivileges=false'),
                        valid + 'Group=root\n'):
            with self.assertRaises(ValueError):
                validate_unit('learndl-schedule-daily_update.service', changed)

    def test_working_directory_is_not_shell_quoted(self):
        contents = service(Path('/home/user/project with spaces'), Path(sys.executable), 'src.automation.watchdog', [])
        self.assertIn('\nWorkingDirectory=/home/user/project with spaces\n', contents)
        self.assertNotIn('WorkingDirectory="', contents)

    def test_verification_error_preserves_stderr(self):
        result = subprocess.CompletedProcess(['systemd-analyze'], 1, '', 'WorkingDirectory= path is not absolute')
        with patch('src.automation.scheduling.installer.subprocess.run', return_value=result):
            with self.assertRaisesRegex(RuntimeError, 'WorkingDirectory= path is not absolute'):
                command(['systemd-analyze', 'verify', 'test.service'])


class TimeoutTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = RunStore(Path(self.temp.name) / 'runs.sqlite')
        self.run_record = {'id': 'run1', 'task': 'daily_update', 'phase': 'running', 'pid': 100,
                    'uid': 123, 'process_created': 1., 'started_at': 100., 'timeout_seconds': 10}
        self.store.put(self.run_record)

    def test_term_grace_then_kill_without_sleeping(self):
        target = 'src.automation.scheduling.runtime.'
        with patch(target + 'members', return_value=[MagicMock()]), patch(target + 'signal_members') as send:
            inspect_timeouts(self.store, now=109)
            send.assert_not_called()
            inspect_timeouts(self.store, now=110)
            self.assertEqual(send.call_args.args[2], signal.SIGTERM)
            inspect_timeouts(self.store, now=139)
            self.assertEqual(send.call_args.args[2], signal.SIGTERM)
            inspect_timeouts(self.store, now=140)
            self.assertEqual(send.call_args.args[2], signal.SIGKILL)
        self.assertEqual(self.store.get('run1')['phase'], 'terminating')
        with patch(target + 'members', return_value=[]), patch('src.api.util.backend.task.TaskDatabase'):
            inspect_timeouts(self.store, now=141)
            inspect_timeouts(self.store, now=200)
        self.assertEqual(self.store.get('run1')['phase'], 'killed')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 1)

    def test_permission_failure_is_not_marked_killed(self):
        with patch('src.automation.scheduling.runtime.members', side_effect=psutil.AccessDenied(100)):
            inspect_timeouts(self.store, now=110)
            inspect_timeouts(self.store, now=170)
        self.assertEqual(self.store.get('run1')['phase'], 'running')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 1)

    def test_pid_reuse_never_signalled(self):
        with patch('src.automation.scheduling.runtime.psutil.Process') as process:
            process.return_value.create_time.return_value = 2.
            with self.assertRaisesRegex(RuntimeError, 'reused'):
                members(self.run_record)

    def test_failed_database_finalization_is_retried(self):
        run: dict = dict(self.run_record, phase='terminating', term_at=110)
        self.store.put(run)
        self.store.link('task1', run['id'])
        task = MagicMock(pid=run['pid'])
        with patch('src.automation.scheduling.runtime.members', return_value=[]), \
             patch('src.api.util.backend.task.TaskDatabase') as database:
            database.return_value.get_task.return_value = task
            database.return_value.update_task.side_effect = RuntimeError('temporary DB failure')
            inspect_timeouts(self.store, now=150)
            self.assertEqual(self.store.get(run['id'])['phase'], 'finalizing')
            database.return_value.update_task.side_effect = None
            inspect_timeouts(self.store, now=210)
        self.assertEqual(self.store.get(run['id'])['phase'], 'killed')
        self.assertEqual(self.store.get(run['id'])['finished_at'], 150)

    def test_normal_finish_and_no_timeout(self):
        with patch('src.automation.scheduling.runtime.members', return_value=[]):
            inspect_timeouts(self.store, now=105)
        self.assertEqual(self.store.get('run1')['phase'], 'error')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 0)

    def test_calendar_result_cannot_override_termination_or_failed_exit(self):
        from src.automation.scheduling.recovery import record
        from src.automation.scheduling.runtime import calendar_exit

        run: dict = dict(self.run_record, schedule_config={'entrypoint': 'daily_update'}, returncode=0)
        record(self.store, run['id'], calendar_result={'status': 'Skipped', 'reason': 'Already done'})
        self.assertEqual(calendar_exit(self.store, run).status, 'skipped')
        self.assertEqual(calendar_exit(self.store, dict(run, returncode=1)).status, '')
        self.assertEqual(calendar_exit(self.store, dict(run, returncode=-9)).status, 'killed')
        self.store.put(dict(run, term_at=110, phase='terminating'))
        with patch('src.automation.scheduling.runtime.members', return_value=[]):
            inspect_timeouts(self.store, now=120)
        self.assertEqual(self.store.get(run['id'])['phase'], 'killed')

    def test_production_exit_notice_keeps_script_summary_and_falls_back_once(self):
        from src.automation.scheduling.runtime import deliver_timeout_events

        run = dict(self.run_record, task='production_model_update', returncode=1)
        self.store.put(run)
        self.store.event(run, 'production_finished', 'A model failed validation.')
        self.store.put(dict(run, id='lost', returncode=-9))
        self.store.put(dict(run, id='no_models', returncode=0))
        self.store.put(dict(run, id='data_wait', returncode=75))
        send = MagicMock(return_value=True)
        with (patch('src.automation.scheduling.runtime.members', return_value=[]),
              patch('src.api.util.backend.task.TaskDatabase')):
            for _ in range(2):
                inspect_timeouts(self.store, now=105)
                deliver_timeout_events(send, self.store)
        self.assertEqual(send.call_count, 2)
        self.assertIn('A model failed validation.', send.call_args_list[0].args[1])
        self.assertIn('Return code: -9', send.call_args_list[1].args[1])
        self.assertEqual(len({call.kwargs['delivery_id'] for call in send.call_args_list}), 2)

    def test_live_process_timeout_and_retry_email(self):
        # A real isolated process ignores TERM, exercising escalation without
        # running project business code or sending mail.
        proc = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print("ready",flush=True); time.sleep(60)'],
                                start_new_session=True, stdout=subprocess.PIPE, text=True)
        try:
            assert proc.stdout is not None
            self.assertEqual(proc.stdout.readline().strip(), 'ready')
            run = dict(self.run_record, pid=proc.pid, process_created=psutil.Process(proc.pid).create_time(), uid=os.getuid())
            self.store.put(run)
            inspect_timeouts(self.store, now=110)
            self.assertIsNone(proc.poll())
            inspect_timeouts(self.store, now=140)
            proc.wait(timeout=5)
            with patch('src.api.util.backend.task.TaskDatabase'):
                inspect_timeouts(self.store, now=141)
                from src.automation.scheduling.runtime import deliver_timeout_events
                send = MagicMock(side_effect=[False, True])
                self.assertFalse(deliver_timeout_events(send, self.store))
                self.assertTrue(deliver_timeout_events(send, self.store))
                self.assertTrue(deliver_timeout_events(send, self.store))
                self.assertEqual(send.call_count, 2)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()


class InstallerTransactionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.units = self.root / 'units'
        self.units.mkdir()
        self.state = self.root / 'state'
        self.state.mkdir()
        self.cron = '# unrelated\n0 20 * * * /home/user/bin/check_onedrive.sh\n'
        self.calls = []
        for name, value in [('UNIT_DIR', self.units), ('read_cron', lambda: self.cron), ('command', self.execute),
                            ('desktop_path', lambda: self.root / 'autostart/learndl.desktop')]:
            patcher = patch('src.automation.scheduling.installer.' + name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch('src.automation.scheduling.installer.psutil.process_iter', return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch('src.automation.scheduling.installer.timer_state', return_value={'ActiveState': 'active', 'UnitFileState': 'enabled'})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.enterContext(patch('src.automation.scheduling.installer.runtime_dir', return_value=self.state))
        self.enterContext(patch('src.automation.scheduling.publication.state_dir', return_value=self.root / 'control'))
        self.config = load_config(ROOT / 'configs/automation', 'mengkjin-server')
        for target, value in [('src.automation.scheduling.autofix_sandbox.preflight', lambda: '/usr/bin/bwrap'),
                              ('src.automation.scheduling.autofix_store.state_dir', lambda root=None: self.root / 'control')]:
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def execute(self, argv, *, input_text=None):
        self.calls.append(argv)
        if argv[:2] == ['sudo', 'install']:
            shutil.copyfile(argv[-2], argv[-1])
        elif argv[:2] == ['sudo', 'mv']:
            Path(argv[-2]).rename(argv[-1])
        elif argv == ['crontab', '-']:
            assert isinstance(input_text, str)
            self.cron = input_text
        return ''

    def plan(self):
        return build_plan(copy.deepcopy(self.config), self.cron, ROOT, Path(sys.executable), 'Asia/Shanghai')

    def test_installation_does_not_race_active_maintenance_worker(self):
        import portalocker
        from src.automation.scheduling.autofix_store import initialize
        control = self.root / 'control'
        initialize(control, ROOT)
        with portalocker.Lock(str(control / 'worker.lock'), mode='r+', timeout=0):
            with self.assertRaises((portalocker.LockException, MaintenanceBusy)):
                apply_plan(self.plan(), self.cron, self.state)
        self.assertEqual(self.calls, [])

    def test_apply_idempotence_and_first_install_rollback(self):
        original = self.cron
        apply_plan(self.plan(), self.cron, self.state)
        self.assertTrue((self.root / 'autostart/learndl.desktop').exists())
        count = len(self.calls)
        apply_plan(self.plan(), self.cron, self.state)
        self.assertEqual(len(self.calls), count)
        backup = json.loads((self.state / 'rollback.json').read_text())
        rollback = {'config': backup['config'], 'units': backup['manifest']['units'],
                    'cron': backup['cron'], 'conflicts': {}, 'global_conflicts': [], 'report': {}}
        apply_plan(rollback, self.cron, self.state)
        self.assertEqual(self.cron, original)
        self.assertFalse((self.state / 'installed.json').exists())
        self.assertFalse((self.root / 'autostart/learndl.desktop').exists())
        self.assertFalse(list(self.units.glob('*.timer')))
        self.assertTrue(list(self.units.glob('*.learndl-disabled')))

    def test_framework_fingerprint_migration_reconciles_without_system_commands(self):
        from src.automation.scheduling.install_impact import PROTOCOL

        apply_plan(self.plan(), self.cron, self.state)
        manifest = self.state / 'manifest.json'
        document = json.loads(manifest.read_text())
        document['install_protocol'] = PROTOCOL - 1
        manifest.write_text(json.dumps(document))
        plan = self.plan()
        self.assertEqual(plan['impact']['mode'], 'exclusive')
        self.assertIn('install_protocol', plan['differences'])
        self.calls.clear()
        apply_plan(plan, self.cron, self.state)
        self.assertEqual(self.plan()['differences'], {})
        self.assertFalse(any(cmd[0] == 'sudo' for cmd in self.calls))

        document = json.loads(manifest.read_text())
        name = 'src/automation/scheduling/runtime.py'
        document['sources'][name] = 'old'
        manifest.write_text(json.dumps(document))
        self.assertEqual(self.plan()['differences'][name]['action'], 'verify_protocol')
        apply_plan(self.plan(), self.cron, self.state)
        self.assertEqual(self.plan()['differences'], {})

    def test_two_periodic_checks_after_install_have_no_pending_notice(self):
        from contextlib import nullcontext
        from src.automation.scheduling import install_check

        apply_plan(self.plan(), self.cron, self.state)
        location = {'host': 'mengkjin-server', 'config_dir': str(ROOT / 'configs/automation')}
        with (patch.object(install_check, 'runtime_dir', return_value=self.state),
              patch.object(install_check, 'context', return_value=location),
              patch.object(install_check, 'installed_config',
                           side_effect=lambda: json.loads((self.state / 'installed.json').read_text())),
              patch.object(install_check.version_patch, 'code_lease', side_effect=lambda *a, **kw: nullcontext()),
              patch.object(install_check, 'clear_episode') as clear,
              patch.object(install_check, 'notify') as notify):
            install_check.check()
            install_check.check()
        self.assertEqual(clear.call_count, 2)
        notify.assert_not_called()

    def test_missing_and_damaged_installed_copies_are_repaired(self):
        from src.automation.scheduling import install_flow

        apply_plan(self.plan(), self.cron, self.state)
        control = self.root / 'control'
        bootstrap = control / 'worker_bootstrap.py'
        policy = control / 'policy.py'
        settings = control / 'worker-settings.json'
        initial = {file: file.read_bytes() for file in (bootstrap, policy, settings)}
        bootstrap.write_bytes(b'old copy')
        policy.unlink()
        old_settings = json.dumps({'root': 'old-root', 'runtime': 'old-runtime'}, indent=2).encode()
        settings.write_bytes(old_settings)
        plan = self.plan()
        self.assertEqual(plan['impact']['mode'], 'exclusive')
        for file in initial:
            self.assertEqual(plan['differences'][str(file)]['action'], 'repair_copy')
        apply_plan(plan, self.cron, self.state)
        self.assertEqual(self.plan()['differences'], {})
        self.assertEqual({file: file.read_bytes() for file in initial}, initial)

        # Rollback restores the actual prior copies, including absence.
        backup = json.loads((self.state / 'rollback.json').read_text())
        apply_plan(install_flow.rollback_plan(backup), self.cron, self.state)
        self.assertEqual(bootstrap.read_bytes(), b'old copy')
        self.assertFalse(policy.exists())
        self.assertEqual(settings.read_bytes(), old_settings)

    def test_apply_fails_if_timer_stays_disabled(self):
        apply_plan(self.plan(), self.cron, self.state)
        timer = 'learndl-watchdog.timer'
        def state(name):
            return {'ActiveState': 'inactive', 'UnitFileState': 'disabled'} if name == timer else {
                'ActiveState': 'active', 'UnitFileState': 'enabled'}
        with patch('src.automation.scheduling.installer.timer_state', side_effect=state):
            plan = self.plan()
            self.assertIn(timer + ' state', plan['differences'])
            with self.assertRaisesRegex(RuntimeError, 'Installation verification failed'):
                apply_plan(plan, self.cron, self.state)
            self.assertNotEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'complete')

    def test_online_schedule_change_keeps_live_task_and_installed_bootstrap(self):
        import portalocker
        apply_plan(self.plan(), self.cron, self.state)
        bootstrap = self.root / 'control/worker_bootstrap.py'
        original = (bootstrap.read_bytes(), bootstrap.stat().st_mtime_ns)
        self.config['schedules']['daily_update']['times'] = ['22:17']
        plan = self.plan()
        self.assertEqual(plan['impact']['mode'], 'config')
        with (self.root / 'control/gate.lock').open('r+') as running:
            portalocker.lock(running, portalocker.LOCK_SH)
            apply_plan(plan, self.cron, self.state)
        self.assertEqual((bootstrap.read_bytes(), bootstrap.stat().st_mtime_ns), original)
        self.assertEqual(json.loads((self.state/'installed.json').read_text())['schedules']['daily_update']['times'], ['22:17'])
        self.assertTrue((self.state/'installed.json').is_symlink())

    def test_removing_backfill_schedule_retires_timers_and_preserves_manual_task(self):
        self.config['schedules']['rcquant_sec_backfill'] = {
            'task': 'rcquant_sec_backfill', 'days': 'daily', 'times': ['21:01'],
        }
        apply_plan(self.plan(), self.cron, self.state)
        timers = ['learndl-schedule-rcquant_sec_backfill.timer', 'learndl-lane-rcquant_sec_backfill.timer']
        for name in timers:
            self.assertTrue((self.units / name).exists())
        del self.config['schedules']['rcquant_sec_backfill']
        apply_plan(self.plan(), self.cron, self.state)
        for name in timers:
            self.assertFalse((self.units / name).exists())
            self.assertTrue((self.units / (name + '.learndl-disabled')).exists())
        installed = json.loads((self.state / 'installed.json').read_text())
        self.assertTrue(installed['tasks']['rcquant_sec_backfill']['enabled'])
        self.assertNotIn('rcquant_sec_backfill', installed['schedules'])

    def test_legacy_module_upgrade_and_rollback_preserve_ledger_and_locks(self):
        from src.automation.scheduling.autofix_store import Store
        legacy = self.plan()
        legacy['units'] = {name: content.replace('src.automation.', 'src.api.task_monitor.')
                           for name, content in legacy['units'].items()}
        legacy['desktop_autostart'] = legacy['desktop_autostart'].replace(
            'src/automation/cli_recovery.py', 'src/api/task_monitor/cli_recovery.py')
        apply_plan(copy.deepcopy(legacy), self.cron, self.state)
        store = Store(self.root/'control')
        item = {'id': 'finished-before-move', 'script': 'scripts/repair.py', 'params': {}}
        store.register([item], 'old')
        store.update(item['id'], attempted=True, phase='success')
        store.enqueue('daily_update', 100)
        inode = (store.directory/'gate.lock').stat().st_ino
        apply_plan(self.plan(), self.cron, self.state)
        saved = json.loads((self.state/'rollback.json').read_text())
        self.assertEqual(saved['manifest']['units'], legacy['units'])
        apply_plan(copy.deepcopy(legacy), self.cron, self.state)
        finished = store.get(item['id'])
        if not isinstance(finished, dict):
            raise AssertionError('missing finished fix')
        self.assertEqual(finished['phase'], 'success')
        self.assertEqual(store.scheduled(), [('daily_update:100', 'daily_update')])
        self.assertEqual((store.directory/'gate.lock').stat().st_ino, inode)
        for name, content in legacy['units'].items():
            self.assertEqual((self.units/name).read_text(), content)

    def test_partial_install_resume_preserves_original_backup(self):
        original = self.cron
        execute = self.execute
        failed = False

        def fail_once(argv, **kwargs):
            nonlocal failed
            if argv[:2] == ['sudo', 'install'] and not failed:
                failed = True
                raise RuntimeError('simulated installation interruption')
            return execute(argv, **kwargs)

        with patch('src.automation.scheduling.installer.command', side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                apply_plan(self.plan(), self.cron, self.state)
        self.assertEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'paused')
        apply_plan(self.plan(), self.cron, self.state)
        self.assertEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'complete')
        self.assertEqual(json.loads((self.state / 'rollback.json').read_text())['cron'], original)

    def test_changed_cron_aborts_before_mutation(self):
        plan = self.plan()
        original = self.cron
        self.cron += '# concurrently edited\n'
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            apply_plan(plan, original, self.state)
        self.assertFalse(list(self.units.iterdir()))

    def test_rollback_after_desktop_written_but_activation_failed(self):
        execute = self.execute
        def fail_activate(argv, **kwargs):
            if argv[:3] == ['sudo', 'systemctl', 'daemon-reload']:
                raise RuntimeError('activation interrupted')
            return execute(argv, **kwargs)
        with patch('src.automation.scheduling.installer.command', side_effect=fail_activate):
            with self.assertRaisesRegex(RuntimeError, 'activation interrupted'):
                apply_plan(self.plan(), self.cron, self.state)
        self.assertTrue((self.root / 'autostart/learndl.desktop').exists())
        backup = json.loads((self.state / 'rollback.json').read_text())
        rollback = {'config': backup['config'], 'units': backup['manifest']['units'],
                    'cron': backup['cron'], 'conflicts': {}, 'global_conflicts': [], 'report': {},
                    'desktop_autostart': backup.get('desktop_autostart')}
        apply_plan(rollback, self.cron, self.state)
        self.assertFalse((self.root / 'autostart/learndl.desktop').exists())


class RunnerTest(unittest.TestCase):
    def scheduling_runtime(self, root):
        # These runner tests use an isolated, already verified installation.
        directory = root / 'scheduling'
        directory.mkdir()
        with version_patch.code_lease(directory) as fd:
            version_patch.initialize(root)
            version_patch.apply_pending(ROOT, root, pass_fds=(fd,), notify=MagicMock(), baseline=version_patch.code_version(ROOT))
        return patch('src.automation.scheduling.runner.runtime_dir', return_value=directory)

    def test_real_runner_registers_and_releases_lock(self):
        from src.automation.scheduling.runner import run
        from src.proj.util.script.script_lock import ScriptLockMultiple
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(ROOT / 'configs/automation', 'mengkjin-server')
            directory = root / 'scripts/1_autorun'
            directory.mkdir(parents=True)
            shutil.copyfile(ROOT / 'tests/automation/fixtures/scheduler_probe.py', directory / '93_daily_update.py')
            with self.scheduling_runtime(root), \
                 patch('src.automation.scheduling.runner.installed_config', return_value=config), \
                 patch('src.automation.scheduling.runtime.runtime_dir', return_value=root), \
                 patch.object(ScriptLockMultiple, 'LOCK_DIR', root / 'locks'), \
                 patch('src.automation.scheduling.runner.resolve_entrypoint', side_effect=lambda name, _: resolve_entrypoint(name, root)):
                self.assertEqual(run('daily_update'), 0)
                store = RunStore(root / 'runs.sqlite')
                records = store.active()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]['returncode'], 0)
                self.assertLessEqual(records[0]['registered_at'], records[0]['started_at'])
                self.assertLessEqual(records[0]['started_at'], records[0]['exited_at'])
                self.assertEqual(records[0]['timeout_seconds'], 43200)
                inspect_timeouts(store)
                self.assertFalse(store.active())
                with ScriptLockMultiple('daily_update', 1, timeout=1, wait_time=2):
                    pass

    def test_locked_skip_does_not_start_or_register_process(self):
        from src.automation.scheduling.runner import run
        from src.proj.util.script.script_lock import ScriptLockMultiple
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(ROOT / 'configs/automation', 'mengkjin-server')
            config['tasks']['daily_update']['overlap'] = 'skip'
            with self.scheduling_runtime(root), \
                 patch('src.automation.scheduling.runner.installed_config', return_value=config), \
                 patch.object(ScriptLockMultiple, 'LOCK_DIR', root / 'locks'), \
                 patch('src.automation.scheduling.runner.subprocess.Popen') as start:
                with ScriptLockMultiple('daily_update', 1, timeout=1):
                    self.assertEqual(run('daily_update'), 0)
                start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
