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
from contextlib import closing
import json
import os
import runpy
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import psutil

from src.ops.scheduling.config import EntrypointError, duration, load_config, resolve_entrypoint, schedule_slots
from src.ops import version_patch
from src.ops.mail_policy import routine_run
from src.ops.scheduling.installer import apply_plan, build_plan, command, service, validate_unit
from src.ops.scheduling.maintenance_gate import MaintenanceBusy
from src.ops.scheduling.process_scope import members
from src.ops.scheduling.run_store import RunStore
from src.ops.scheduling.runtime import inspect_timeouts
from src.ops.watchdog import default_jobs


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
        with patch('src.ops.watchdog.MACHINE.cuda_server', False):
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

    def test_training_script_numbers_do_not_change_installed_units(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / 'scripts'
            training = scripts / '4_train'
            training.mkdir(parents=True)
            (scripts / '1_autorun').symlink_to(ROOT / 'scripts/1_autorun')
            names = ('schedule_model', 'train_model', 'train_rl_experiment',
                     'resume_rl_experiment', 'factor_sequence_verify')
            for name in names:
                (training / resolve_entrypoint(name).name).touch()
            before = build_plan(self.config, root, Path(sys.executable))
            for name in names:
                with self.subTest(name=name):
                    script = resolve_entrypoint(name, root)
                    prefix = '.' if script.name.startswith('.') else ''
                    for number in ('091_', ''):
                        script = script.rename(training / f'{prefix}{number}{name}.py')
                        self.assertEqual(resolve_entrypoint(name, root), script)
            after = build_plan(self.config, root, Path(sys.executable))
            self.assertEqual(before['units'], after['units'])
            self.assertEqual(before['config'], after['config'])
            for name in names:
                with self.subTest(name=name):
                    duplicate = training / f'22_{name}.py'
                    duplicate.touch()
                    with self.assertRaisesRegex(EntrypointError, f'Ambiguous script for .{name}'):
                        build_plan(self.config, root, Path(sys.executable))
                    duplicate.unlink()
            (training / 'schedule_model.py').rename(training / 'schedule_model_backup.py')
            with self.assertRaisesRegex(EntrypointError, 'Missing script for .schedule_model'):
                build_plan(self.config, root, Path(sys.executable))

    def test_installer_rejects_a_missing_registered_script(self):
        with tempfile.TemporaryDirectory() as temp:
            config = dict(self.config, tasks={'weekly_update': self.config['tasks']['weekly_update']})
            with self.assertRaisesRegex(EntrypointError, 'Missing script for .weekly_update'):
                build_plan(config, Path(temp), Path(sys.executable))

    def test_nightly_maintenance_replaces_the_independent_nine_pm_timer(self):
        plan = build_plan(self.config, ROOT, Path(sys.executable))
        task = 'nightly_maintenance'
        self.assertEqual(plan['units'][f'learndl-schedule-{task}.timer'].count('21:00:00 Asia/Shanghai'), 7)
        self.assertEqual(self.config['tasks'][task]['channel'], 'independent')
        self.assertEqual(self.config['tasks'][task]['lock_group'], 'rcquant_sec_backfill')
        self.assertIsNone(self.config['tasks'][task]['timeout_seconds'])
        self.assertNotIn('learndl-schedule-rcquant_sec_none.timer', plan['units'])

    def test_production_update_is_installed_at_midnight_plus_ten(self):
        plan = build_plan(self.config, ROOT, Path(sys.executable))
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
            plan = build_plan(config, ROOT, Path('/venv/bin/python'))
            self.assertEqual(plan['report']['rcquant_sec_backfill']['managed_slots'], 0)
            self.assertFalse(any('rcquant_sec_backfill' in unit for unit in plan['units']))
            self.assertNotIn('cron', plan)

    def test_daily_companions_calendar_locks_and_archive_only_delivery(self):
        from src.ops.tasks import ScriptHeader

        plan = build_plan(self.config, ROOT, Path(sys.executable))
        self.assertEqual(self.config['timezone'], 'Asia/Shanghai')
        for task, times, lock, overlap in [
            ('announcement_update', ['07:15', '18:05'], 'announcement_update', 'skip'),
            ('storage_insights', ['08:30'], 'daily_update', 'wait'),
        ]:
            settings = self.config['tasks'][task]
            self.assertEqual((settings['lock_group'], settings['overlap']), (lock, overlap))
            self.assertEqual(plan['report'][task]['managed_slots'], len(times) * 7)
            for when in times:
                self.assertIn(when + ':00', plan['units'][f'learndl-schedule-{task}.timer'])
            header = ScriptHeader.read_from_file(resolve_entrypoint(task), strict=True)
            self.assertIs(header.email, False)
            self.assertIs(header.mail_sync, True)
            with patch('src.ops.tasks.ScriptTool') as tool:
                runpy.run_path(str(resolve_entrypoint(task)))
                self.assertEqual(tool.call_args.args, (task,))
                self.assertIs(tool.call_args.kwargs['email'], False)
                self.assertIs(tool.call_args.kwargs['mail_sync'], True)
                self.assertEqual(tool.call_args.kwargs.get('lock_name', task), lock)
            for kind in ('started', 'finished', 'timeout'):
                self.assertTrue(routine_run(kind, {'task': task}, {'phase': 'error'}, {}))
        self.assertFalse(routine_run('finished', {'task': 'daily_update'}, {}, {}))

    def test_calendar_ownership_follows_backend(self):
        plan = build_plan(self.config, ROOT, Path(sys.executable))
        self.assertEqual(plan['report']['daily_update']['managed_slots'], 35)
        self.assertIn('18:30:00', plan['units']['learndl-schedule-daily_update.timer'])
        self.config['tasks']['daily_update']['backend'] = 'cron'
        plan = build_plan(self.config, ROOT, Path(sys.executable))
        self.assertEqual(plan['report']['daily_update']['managed_slots'], 0)
        self.assertNotIn('learndl-schedule-daily_update.timer', plan['units'])
        self.assertNotIn('cron', plan)

    def test_invalid_calendar(self):
        for schedule in ({'times': ['25:00']}, {'every_minutes': 0}, {'every_minutes': 7}):
            with self.assertRaises(ValueError):
                schedule_slots(schedule)

    def test_manifest_cannot_install_privileged_or_injected_service(self):
        valid = service(ROOT, Path(sys.executable), 'src.ops.scheduling.runner', ['run', 'daily_update'])
        validate_unit('learndl-schedule-daily_update.service', valid)
        for changed in (valid + 'ExecStartPre=/bin/evil\n',
                        valid.replace('After=network-online.target', 'After=poweroff.target'),
                        valid.replace('NoNewPrivileges=true', 'NoNewPrivileges=false'),
                        valid + 'Group=root\n'):
            with self.assertRaises(ValueError):
                validate_unit('learndl-schedule-daily_update.service', changed)

    def test_working_directory_is_not_shell_quoted(self):
        contents = service(Path('/home/user/project with spaces'), Path(sys.executable), 'src.ops.watchdog', [])
        self.assertIn('\nWorkingDirectory=/home/user/project with spaces\n', contents)
        self.assertNotIn('WorkingDirectory="', contents)

    def test_verification_error_preserves_stderr(self):
        result = subprocess.CompletedProcess(['systemd-analyze'], 1, '', 'WorkingDirectory= path is not absolute')
        with patch('src.ops.scheduling.installer.subprocess.run', return_value=result):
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
        target = 'src.ops.scheduling.process_scope.'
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
        with patch(target + 'members', return_value=[]), patch('src.ops.tasks.task.TaskDatabase'):
            inspect_timeouts(self.store, now=141)
            inspect_timeouts(self.store, now=200)
        self.assertEqual(self.store.get('run1')['phase'], 'killed')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 1)

    def test_permission_failure_is_not_marked_killed(self):
        with patch('src.ops.scheduling.process_scope.members', side_effect=psutil.AccessDenied(100)):
            inspect_timeouts(self.store, now=110)
            inspect_timeouts(self.store, now=170)
        self.assertEqual(self.store.get('run1')['phase'], 'running')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 1)

    def test_pid_reuse_never_signalled(self):
        with patch('src.ops.scheduling.process_scope.psutil.Process') as process:
            process.return_value.create_time.return_value = 2.
            with self.assertRaisesRegex(RuntimeError, 'reused'):
                members(self.run_record)

    def test_calendar_timeout_excludes_the_stop_observer_and_the_next_tick(self):
        from src.ops.scheduling.autofix_store import state_dir
        from src.ops.scheduling.process_scope import signal_members

        unit, invocation = 'learndl-lane-daily_update.service', 'a' * 32
        run = dict(self.run_record, calendar_service_unit=unit, invocation_id=invocation)
        child, observer, next_tick = [MagicMock(pid=pid) for pid in (100, 200, 300)]
        for proc in (child, observer, next_tick):
            proc.uids.return_value.real = self.run_record['uid']
            proc.create_time.return_value = self.run_record['process_created']
            proc.environ.return_value = {'INVOCATION_ID': invocation}
        child.cmdline.return_value = [sys.executable, 'script.py']
        observer.cmdline.return_value = [sys.executable, str(state_dir() / 'worker_bootstrap.py'), 'calendar-stop', unit]
        next_tick.environ.return_value = {'INVOCATION_ID': 'b' * 32}
        with (patch('src.ops.scheduling.process_scope.in_run_scope', return_value=True),
              patch('src.ops.scheduling.process_scope.psutil.Process', return_value=child),
              patch('src.ops.scheduling.process_scope.psutil.process_iter', return_value=[child, observer, next_tick])):
            self.assertEqual(members(run), [child])
            signal_members(run, [child, observer, next_tick], signal.SIGTERM)
        child.send_signal.assert_called_once_with(signal.SIGTERM)
        observer.send_signal.assert_not_called()
        next_tick.send_signal.assert_not_called()

    def test_failed_database_finalization_is_retried(self):
        run: dict = dict(self.run_record, phase='terminating', term_at=110)
        self.store.put(run)
        self.store.link('task1', run['id'])
        task = MagicMock(pid=run['pid'])
        with patch('src.ops.scheduling.process_scope.members', return_value=[]), \
             patch('src.ops.tasks.task.TaskDatabase') as database:
            database.return_value.get_task.return_value = task
            database.return_value.update_task.side_effect = RuntimeError('temporary DB failure')
            inspect_timeouts(self.store, now=150)
            self.assertEqual(self.store.get(run['id'])['phase'], 'finalizing')
            database.return_value.update_task.side_effect = None
            inspect_timeouts(self.store, now=210)
        self.assertEqual(self.store.get(run['id'])['phase'], 'killed')
        self.assertEqual(self.store.get(run['id'])['finished_at'], 150)

    def test_normal_finish_and_no_timeout(self):
        self.store.put(dict(self.run_record, id='null-code', returncode=None))
        with patch('src.ops.scheduling.process_scope.members', return_value=[]):
            inspect_timeouts(self.store, now=105)
        self.assertEqual(self.store.get('run1')['phase'], 'error')
        self.assertEqual(self.store.get('null-code')['phase'], 'error')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 0)

    def _record_calendar_skip(self, task: str = 'daily_update', **fields) -> tuple[dict, Path]:
        from src.ops.scheduling.recovery import record
        from src.ops.tasks.database import TaskDatabase

        run: dict = dict(self.run_record, task=task, schedule_config={'entrypoint': task}, **fields)
        self.store.put(run)
        script = f'1_autorun/0_{task}.py'
        task_id = f'{script}@101'
        path = Path(self.temp.name) / 'tasks.sqlite'
        self.enterContext(patch.object(TaskDatabase, 'get_db_path', return_value=path))
        TaskDatabase()
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                INSERT INTO task_records (task_id, script, cmd, create_time, status, pid, start_time, end_time, exit_code)
                VALUES (?, ?, ?, 101, 'skipped', ?, 101, 102, 0)
            """, (task_id, script, script, run['pid']))
        self.store.link(task_id, run['id'])
        record(self.store, run['id'], calendar_result={'status': 'Skipped', 'reason': 'Already done'})
        return run, path

    def test_calendar_skip_recovers_when_only_the_parent_exit_code_is_missing(self):
        from src.ops.scheduling.runtime import calendar_exit

        run, _ = self._record_calendar_skip()
        for override in ({}, {'returncode': None}):
            with self.subTest(override=override):
                current = dict(run, **override)
                self.store.put(current)
                self.assertEqual(calendar_exit(self.store, current).queue_state, 'skipped')
                with patch('src.ops.scheduling.process_scope.members', return_value=[]):
                    inspect_timeouts(self.store, now=105)
                finished = self.store.get(run['id'])
                self.assertEqual(finished['phase'], 'skipped')
                self.assertEqual(finished['result_reason'], 'Already done')
                self.assertIsNone(finished.get('returncode'))
                self.assertEqual('returncode' in finished, 'returncode' in override)

    def test_missing_calendar_exit_requires_both_receipts_for_the_same_execution(self):
        from src.ops.scheduling.recovery import record
        from src.ops.scheduling.runtime import calendar_exit

        run, path = self._record_calendar_skip()
        for column, value, actual in [('pid', 999, 100), ('start_time', 99, 101), ('end_time', None, 102),
                                      ('status', 'complete', 'skipped'), ('exit_code', 1, 0)]:
            with self.subTest(column=column), closing(sqlite3.connect(path)) as db, db:
                db.execute(f'UPDATE task_records SET {column} = ?', (value,))
                db.commit()
                self.assertEqual(calendar_exit(self.store, run).queue_state, 'failed')
                db.execute(f'UPDATE task_records SET {column} = ?', (actual,))

        record(self.store, run['id'], calendar_result={})
        self.assertEqual(calendar_exit(self.store, run).queue_state, 'failed')
        record(self.store, run['id'], calendar_result={'status': 'Skipped', 'reason': 'Already done'})
        self.store.link('second-task', run['id'])
        self.assertEqual(calendar_exit(self.store, run).queue_state, 'failed')

    def test_calendar_skip_waits_for_live_runner_and_rechecks_actual_exit(self):
        run, _ = self._record_calendar_skip(returncode=None, runner_pid=200, runner_created=2.)

        def observe_exit(pid):
            self.store.put(dict(run, returncode=2))
            raise psutil.NoSuchProcess(pid)

        with (patch('src.ops.scheduling.process_scope.members', return_value=[]),
              patch('src.ops.scheduling.process_scope.psutil.Process') as process):
            process.return_value.create_time.return_value = run['runner_created']
            process.return_value.status.return_value = psutil.STATUS_RUNNING
            inspect_timeouts(self.store, now=105)
            self.assertEqual(self.store.get(run['id'])['phase'], 'running')
            process.side_effect = observe_exit
            inspect_timeouts(self.store, now=109)
        finished = self.store.get(run['id'])
        self.assertEqual(finished['phase'], 'error')
        self.assertEqual(finished['returncode'], 2)

    def test_calendar_skip_retries_when_the_linked_task_database_is_busy(self):
        from src.ops.tasks.readonly_sqlite import read_rows

        run, _ = self._record_calendar_skip()
        with (patch('src.ops.scheduling.process_scope.members', return_value=[]),
              patch('src.ops.tasks.readonly_sqlite.read_rows', side_effect=sqlite3.OperationalError('database is locked')) as read):
            inspect_timeouts(self.store, now=105)
            self.assertEqual(self.store.get(run['id'])['phase'], 'running')
            self.assertTrue(read.call_args.kwargs['strict'])
            read.side_effect = read_rows
            inspect_timeouts(self.store, now=165)
        self.assertEqual(self.store.get(run['id'])['phase'], 'skipped')

    def test_calendar_skip_waits_for_linked_completion_journal_to_reach_sqlite(self):
        from src.proj.util.script.task_journal import save_journal

        run, path = self._record_calendar_skip()
        journal = Path(self.temp.name) / 'completion.json'
        with (closing(sqlite3.connect(path)) as db,
              patch('src.proj.util.script.task_journal.journal_path', return_value=journal),
              patch('src.ops.scheduling.process_scope.members', return_value=[])):
            with db:
                db.execute("UPDATE task_records SET status='running', end_time=NULL, exit_code=NULL")
            save_journal(self.store.links(run['id'])[0], 'completion', {'status': 'skipped', 'exit_code': 0, 'end_time': 102})
            inspect_timeouts(self.store, now=105)
            self.assertEqual(self.store.get(run['id'])['phase'], 'running')
            with db:
                db.execute("UPDATE task_records SET status='skipped', end_time=102, exit_code=0")
            journal.unlink()
            inspect_timeouts(self.store, now=165)
        self.assertEqual(self.store.get(run['id'])['phase'], 'skipped')

    def test_watchdog_waits_for_the_systemd_stop_observer(self):
        from src.ops.scheduling import recovery
        from src.ops.scheduling.worker_bootstrap import calendar_stop_post

        unit, invocation = 'learndl-lane-daily_update.service', 'a' * 32
        run, _ = self._record_calendar_skip(calendar_service_unit=unit, boot_id='boot',
                                            runner_pid=200, runner_created=2., invocation_id=invocation)
        active = subprocess.CompletedProcess([], 0, f'Id={unit}\nInvocationID={invocation}\nActiveState=deactivating\n')
        with (patch('src.ops.scheduling.process_scope.members', return_value=[]),
              patch('src.ops.scheduling.process_scope.previous_boot', return_value=False),
              patch('src.ops.scheduling.process_scope.psutil.Process', side_effect=psutil.NoSuchProcess(200)),
              patch.object(recovery, 'boot_id', return_value='boot'),
              patch.object(recovery.subprocess, 'run', side_effect=[subprocess.TimeoutExpired('systemctl show', 2), active]) as systemctl):
            inspect_timeouts(self.store, now=105)
            self.assertEqual(self.store.get(run['id'])['phase'], 'running')
            inspect_timeouts(self.store, now=115)
            self.assertEqual(self.store.get(run['id'])['phase'], 'running')
            env = dict(INVOCATION_ID=invocation, SERVICE_RESULT='success', EXIT_CODE='exited', EXIT_STATUS='0')
            with patch.dict(os.environ, env):
                calendar_stop_post(self.store.path.parent, unit, 'boot')
            inspect_timeouts(self.store, now=165)
        self.assertEqual(self.store.get(run['id'])['phase'], 'skipped')
        self.assertEqual(systemctl.call_count, 2)

    def test_calendar_skip_cannot_supersede_a_concurrent_installation_stop(self):
        from src.ops.scheduling.force_install import mark_run
        from src.ops.scheduling.runtime import _linked_calendar_skip

        run, _ = self._record_calendar_skip()

        def observe_skip(store, current):
            receipt = _linked_calendar_skip(store, current)
            mark_run(store, current['id'], 'install1')
            return receipt

        with patch('src.ops.scheduling.process_scope.members', return_value=[]):
            with patch('src.ops.scheduling.runtime._linked_calendar_skip', side_effect=observe_skip):
                inspect_timeouts(self.store, now=105)
            stopped = self.store.get(run['id'])
            self.assertEqual(stopped['phase'], 'terminating')
            self.assertEqual(stopped['installation_stop'], 'install1')
            with patch('src.ops.tasks.task.TaskDatabase') as database:
                inspect_timeouts(self.store, now=106)
            self.assertEqual(database.return_value.update_task.call_args.kwargs['status'], 'killed')
        self.assertEqual(self.store.get(run['id'])['phase'], 'killed')

    def test_calendar_skip_cannot_supersede_a_concurrently_observed_exit(self):
        from src.ops.scheduling.runtime import _linked_calendar_skip

        run, _ = self._record_calendar_skip()

        def observe_skip(store, current):
            receipt = _linked_calendar_skip(store, current)
            store.put(dict(current, returncode=2))
            return receipt

        with patch('src.ops.scheduling.process_scope.members', return_value=[]):
            with patch('src.ops.scheduling.runtime._linked_calendar_skip', side_effect=observe_skip):
                inspect_timeouts(self.store, now=105)
            self.assertEqual(self.store.get(run['id'])['phase'], 'running')
            inspect_timeouts(self.store, now=106)
        finished = self.store.get(run['id'])
        self.assertEqual(finished['phase'], 'error')
        self.assertEqual(finished['returncode'], 2)

    def test_calendar_result_cannot_override_termination_or_failed_exit(self):
        from src.ops.scheduling.runtime import calendar_exit

        run, _ = self._record_calendar_skip()
        self.assertEqual(calendar_exit(self.store, dict(run, returncode=0)).status, 'skipped')
        self.assertEqual(calendar_exit(self.store, dict(run, returncode=1)).status, '')
        self.assertEqual(calendar_exit(self.store, dict(run, returncode=-9)).status, 'killed')
        self.assertEqual(calendar_exit(self.store, dict(run, returncode=143)).queue_state, 'failed')
        self.store.put(dict(run, returncode=None, term_at=110, phase='terminating'))
        with (patch('src.ops.scheduling.process_scope.members', return_value=[]),
              patch('src.ops.tasks.task.TaskDatabase') as database):
            inspect_timeouts(self.store, now=120)
            self.assertEqual(database.return_value.update_task.call_args.kwargs['status'], 'killed')
        self.assertEqual(self.store.get(run['id'])['phase'], 'killed')

    def test_calendar_skip_is_suppressed_by_a_stop_or_system_failure(self):
        from src.ops.scheduling.recovery import record
        from src.ops.scheduling.runtime import calendar_exit

        run, _ = self._record_calendar_skip()
        for change in ({'operator_stop': 'operator'}, {'installation_stop': 'upgrade'}, {'boot_id': 'old-boot'}):
            with self.subTest(change=change):
                self.assertEqual(calendar_exit(self.store, dict(run, **change)).queue_state, 'failed')
        record(self.store, run['id'], service_result='signal', service_exit_code='killed', service_exit_status='TERM')
        self.assertEqual(calendar_exit(self.store, run).queue_state, 'failed')

    def test_production_reports_dont_treat_a_recovered_skip_as_failure(self):
        run, _ = self._record_calendar_skip(task='production_model_update')
        with patch('src.ops.scheduling.process_scope.members', return_value=[]):
            inspect_timeouts(self.store, now=105)
        self.assertEqual(self.store.get(run['id'])['phase'], 'skipped')
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM events').fetchone()[0], 0)

    def test_production_exit_notice_keeps_script_summary_and_falls_back_once(self):
        from src.ops.scheduling.run_notifications import deliver_timeout_events

        run = dict(self.run_record, task='production_model_update', returncode=1)
        self.store.put(run)
        self.store.event(run, 'production_finished', 'A model failed validation.')
        self.store.put(dict(run, id='lost', returncode=-9))
        self.store.put(dict(run, id='no_models', returncode=0))
        self.store.put(dict(run, id='data_wait', returncode=75))
        send = MagicMock(return_value=True)
        with (patch('src.ops.scheduling.process_scope.members', return_value=[]),
              patch('src.ops.tasks.task.TaskDatabase')):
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
            with patch('src.ops.tasks.task.TaskDatabase'):
                inspect_timeouts(self.store, now=141)
                from src.ops.scheduling.run_notifications import deliver_timeout_events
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
        self.calls = []
        for name, value in [('UNIT_DIR', self.units), ('command', self.execute),
                            ('desktop_path', lambda: self.root / 'autostart/learndl.desktop')]:
            patcher = patch('src.ops.scheduling.installer.' + name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch('src.ops.scheduling.installer.psutil.process_iter', return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch('src.ops.scheduling.installer.timer_state', return_value={'ActiveState': 'active', 'UnitFileState': 'enabled'})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.enterContext(patch('src.ops.scheduling.installer.runtime_dir', return_value=self.state))
        self.enterContext(patch('src.ops.scheduling.publication.state_dir', return_value=self.root / 'control'))
        self.config = load_config(ROOT / 'configs/automation', 'mengkjin-server')
        for target, value in [('src.ops.scheduling.autofix_sandbox.preflight', lambda: '/usr/bin/bwrap'),
                              ('src.ops.scheduling.autofix_store.state_dir', lambda root=None: self.root / 'control')]:
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_upgrade_checks_installation_on_current_head_without_cleaning(self):
        from src.ops.scheduling.manual_pull import ManualPull
        from src.ops.scheduling import installer

        with patch.object(sys, 'argv', ['installer', 'upgrade']), patch.object(sys, 'platform', 'linux'), \
                patch.object(os, 'getuid', return_value=1000), patch.object(sys.stdin, 'isatty', return_value=False), \
                patch.object(ManualPull, 'incoming_head', return_value=None), \
                patch.object(subprocess, 'check_output', return_value='a' * 40 + '\n'), \
                patch.object(ManualPull, 'run') as pull, patch.object(subprocess, 'run') as child:
            child.return_value.returncode = 0
            self.assertEqual(installer.main(), 0)
            child.assert_called_once_with([sys.executable, '-m', installer.__name__, 'defer', '--host',
                                           installer.socket.gethostname().split('.')[0], '--approved-head', 'a' * 40])
            pull.assert_not_called()

    def test_manual_upgrade_pulls_during_active_tasks_then_checks_deferred_install(self):
        from src.ops.scheduling.manual_pull import ManualPull
        from src.ops.scheduling import installer

        commit = 'a' * 40
        control = self.root / 'control'
        control.mkdir(exist_ok=True)
        with (
            (control / 'gate.lock').open('a') as reader,
            version_patch.code_lease(self.state, shared=True),
            patch.object(sys, 'platform', 'linux'),
            patch.object(os, 'getuid', return_value=1000),
            patch('src.ops.scheduling.maintenance_gate.permit') as permit,
            patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value='training is active') as blocker,
            patch.object(ManualPull, 'incoming_head', return_value=commit),
            patch.object(ManualPull, 'run') as pull,
            patch.object(subprocess, 'run') as child,
        ):
            installer.portalocker.lock(reader, installer.portalocker.LOCK_SH)
            pull.side_effect = subprocess.CalledProcessError(1, 'git', stderr='pull diagnostic')
            with self.assertRaisesRegex(RuntimeError, 'pull diagnostic'):
                installer._upgrade('server', self.root)
            child.assert_not_called()
            pull.side_effect = None
            child.return_value.returncode = 0
            self.assertEqual(installer._upgrade('server', self.root), 0)
            pull.assert_called_with(target=commit)
            child.assert_called_once_with([sys.executable, '-m', installer.__name__, 'defer', '--host', 'server',
                                           '--approved-head', commit, '--config-dir', str(self.root)])
            permit.assert_not_called()
            blocker.assert_not_called()

    def execute(self, argv, *, input_text=None):
        self.calls.append(argv)
        if argv[:2] == ['sudo', 'install']:
            shutil.copyfile(argv[-2], argv[-1])
        elif argv[:2] == ['sudo', 'mv']:
            Path(argv[-2]).rename(argv[-1])
        self.assertNotEqual(argv[0], 'crontab')
        return ''

    def plan(self):
        return build_plan(copy.deepcopy(self.config), ROOT, Path(sys.executable))

    def test_installation_does_not_race_active_maintenance_worker(self):
        import portalocker
        from src.ops.scheduling.autofix_store import initialize
        control = self.root / 'control'
        initialize(control, ROOT)
        with portalocker.Lock(str(control / 'worker.lock'), mode='r+', timeout=0):
            with self.assertRaises((portalocker.LockException, MaintenanceBusy)):
                apply_plan(self.plan(), self.state)
        self.assertEqual(self.calls, [])

    def test_apply_idempotence_and_first_install_rollback(self):
        apply_plan(self.plan(), self.state)
        self.assertTrue((self.root / 'autostart/learndl.desktop').exists())
        count = len(self.calls)
        apply_plan(self.plan(), self.state)
        self.assertEqual(len(self.calls), count)
        backup = json.loads((self.state / 'rollback.json').read_text())
        rollback = {'config': backup['config'], 'units': backup['manifest']['units'],
                    'conflicts': {}, 'global_conflicts': [], 'report': {}}
        apply_plan(rollback, self.state)
        self.assertFalse((self.state / 'installed.json').exists())
        self.assertFalse((self.root / 'autostart/learndl.desktop').exists())
        self.assertFalse(list(self.units.glob('*.timer')))
        self.assertTrue(list(self.units.glob('*.learndl-disabled')))

    def test_installation_manifest_protocol_migration_reconciles_without_system_commands(self):
        from src.ops.scheduling.install_impact import PROTOCOL

        apply_plan(self.plan(), self.state)
        manifest = self.state / 'manifest.json'
        document = json.loads(manifest.read_text())
        document['install_protocol'] = PROTOCOL - 1
        manifest.write_text(json.dumps(document))
        plan = self.plan()
        self.assertEqual(plan['impact']['mode'], 'exclusive')
        self.assertIn('install_protocol', plan['differences'])
        self.calls.clear()
        apply_plan(plan, self.state)
        self.assertEqual(self.plan()['differences'], {})
        self.assertFalse(any(cmd[0] == 'sudo' for cmd in self.calls))

    def test_cli_preview_changes_shows_only_drift_and_does_not_apply(self):
        from src.ops.scheduling import installer

        apply_plan(self.plan(), self.state)
        self.calls.clear()
        with (patch.object(sys, 'argv', ['installer', 'plan', '--host', 'mengkjin-server', '--diff']),
              patch.object(installer.logger, 'info') as output):
            self.assertEqual(installer.main(), 0)
            output.assert_called_once_with('Already up to date. No installation changes.')
            output.reset_mock()
            unit = self.units / 'learndl-watchdog.service'
            original = unit.read_text()
            unit.write_text(original.replace('TimeoutStopSec=30s', 'TimeoutStopSec=45s'))
            self.assertEqual(installer.main(), 0)
            output.assert_called_once()
            message = output.call_args.args[0]
            self.assertIn('Pending installation changes: 1', message)
            self.assertIn('learndl-watchdog.service [install]', message)
            self.assertIn('-TimeoutStopSec=45s', message)
            self.assertIn('+TimeoutStopSec=30s', message)
            self.assertNotIn('learndl-watchdog.timer', message)
            self.assertNotIn('sources', message)
            self.assertNotIn('report', message)
            self.assertIn('TimeoutStopSec=45s', unit.read_text())
        self.assertEqual(self.calls, [])

    def test_two_periodic_checks_after_install_have_no_pending_notice(self):
        from contextlib import nullcontext
        from src.ops.scheduling import install_check

        apply_plan(self.plan(), self.state)
        manifest = self.state / 'manifest.json'
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), cron='private legacy commands')))
        location = {'host': 'mengkjin-server', 'config_dir': str(ROOT / 'configs/automation')}
        with (patch.object(install_check, 'runtime_dir', return_value=self.state),
              patch.object(install_check, 'context', return_value=location),
              patch.object(install_check, 'installed_config',
                           side_effect=lambda: json.loads((self.state / 'installed.json').read_text())),
              patch.object(install_check.patch_admission, 'code_lease', side_effect=lambda *a, **kw: nullcontext()),
              patch.object(install_check, 'clear_episode') as clear,
              patch.object(install_check, 'notify') as notify):
            install_check.check()
            install_check.check()
        self.assertEqual(clear.call_count, 2)
        notify.assert_not_called()

    def test_monitor_and_cli_aliases_produce_the_same_verified_plan(self):
        env_bin = self.root / 'venv/bin'
        env_bin.mkdir(parents=True)
        python = env_bin / 'python'
        python.symlink_to(sys.executable)
        alias = env_bin / 'python3'
        alias.symlink_to(python.name)
        cli = build_plan(self.config, ROOT, python)
        apply_plan(cli, self.state)
        monitor = build_plan(self.config, ROOT, alias)
        self.assertEqual(monitor['differences'], {})
        self.assertEqual(monitor['units'], cli['units'])
        self.assertIn(str(python), monitor['desktop_autostart'])
        alias.unlink()
        alias.touch()
        distinct = build_plan(self.config, ROOT, alias)
        self.assertIn('learndl-watchdog.service', distinct['differences'])
        self.assertIn('desktop-autostart', distinct['differences'])

    def test_live_service_drift_requires_exclusive_admission_even_after_preview(self):
        from src.ops.scheduling import installer
        apply_plan(self.plan(), self.state)
        name = 'learndl-git-update.service'
        unit = self.units / name
        expected = unit.read_text()
        online_plan = self.plan()
        self.assertEqual(online_plan['impact']['mode'], 'config')
        unit.write_text(expected.replace('ExecStart=', 'ExecStart=/different-command '))
        self.calls.clear()
        with self.assertRaisesRegex(MaintenanceBusy, 'changed after planning'):
            apply_plan(online_plan, self.state)
        self.assertEqual(self.calls, [])
        repair = self.plan()
        self.assertEqual(repair['impact']['mode'], 'exclusive')
        self.assertIsNone(repair['differences'][name]['groups'])
        with (self.root / 'control/gate.lock').open('r+') as reader:
            installer.portalocker.lock(reader, installer.portalocker.LOCK_SH)
            with self.assertRaises(MaintenanceBusy):
                apply_plan(repair, self.state)
        apply_plan(repair, self.state)
        self.assertEqual(unit.read_text(), expected)

    def test_failed_deferred_install_restores_live_units_and_prior_manifest(self):
        from src.ops.scheduling import install_flow, install_privileged, installer

        apply_plan(self.plan(), self.state)
        manifest = json.loads((self.state / 'manifest.json').read_text())
        service_name = 'learndl-watchdog.service'
        service_file = self.units / service_name
        live = '# locally tuned\r\n' + service_file.read_text()
        service_file.write_bytes(live.encode())
        missing_timer = self.units / 'learndl-deferred.timer'
        missing_timer.unlink()
        self.config['watchdog']['tick_seconds'] = 1800
        plan = self.plan()
        desired = plan['units'][service_name]
        self.assertEqual(len({manifest['units'][service_name], live, desired}), 3)
        approval = {'id': 'regression', 'expires_at': time.time() + 600,
                    'allowed_units': {service_name: [live, desired]}}
        installs = []

        def command(argv, **kwargs):
            if argv[:2] == ['sudo', 'install'] and argv[-1] == str(service_file):
                content = Path(argv[-2]).read_bytes().decode()
                install_privileged.execute({'argv': argv, 'content': content}, approval)
                installs.append(content)
            elif argv[:3] == ['sudo', 'systemctl', 'daemon-reload'] and installs == [desired]:
                raise RuntimeError('simulated activation failure')
            else:
                return self.execute(argv, **kwargs)

        with (patch.object(install_flow, 'runtime_dir', return_value=self.state),
              patch.object(install_privileged, 'UNITS', self.units),
              patch.object(installer, 'command', side_effect=command),
              self.assertRaisesRegex(RuntimeError, '^simulated activation failure$')):
            install_flow.transact({'plan': plan})
        self.assertEqual(installs, [desired, live])
        self.assertEqual(service_file.read_bytes(), live.encode())
        self.assertFalse(missing_timer.exists())
        self.assertEqual(json.loads((self.state / 'manifest.json').read_text()), manifest)
        self.assertEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'complete')
        backup = json.loads((self.state / 'rollback.json').read_text())
        del backup['unit_files']
        self.assertEqual(install_flow.rollback_plan(backup)['units'], manifest['units'])

    def test_cli_rollback_releases_repair_only_after_restore_and_ignores_legacy_cron(self):
        from src.ops.scheduling import installer, install_request
        import portalocker
        fake_cron = self.root / 'crontab'
        marker = self.root / 'cron-accessed'
        fake_cron.write_text('#!/bin/sh\ntouch "$CRON_PROBE"\nexit 1\n')
        fake_cron.chmod(0o755)
        self.enterContext(patch.dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ['PATH'],
                                     CRON_PROBE=str(marker)))
        apply_plan(self.plan(), self.state)
        backup_path = self.state / 'rollback.json'
        backup = json.loads(backup_path.read_text())
        backup['cron'] = backup['manifest']['cron'] = 'historical private command'
        backup_path.write_text(json.dumps(backup))
        self.enterContext(patch.object(install_request, 'directory', return_value=self.root / 'requests'))
        install_request.save({'phase': 'repair_required', 'id': 'repair'})
        self.enterContext(patch.object(sys, 'argv', ['installer', 'rollback']))
        self.enterContext(patch.object(sys, 'platform', 'linux'))
        self.enterContext(patch.object(os, 'getuid', return_value=1000))
        with portalocker.Lock(str(self.state / 'install.lock'), timeout=0):
            with self.assertRaises(MaintenanceBusy):
                installer.main()
        self.assertEqual(install_request.current()['phase'], 'repair_required')
        def interrupt_restore(argv, **kwargs):
            if argv[:3] == ['sudo', 'systemctl', 'daemon-reload']:
                raise RuntimeError('restore failed')
            return self.execute(argv, **kwargs)
        with patch.object(installer, 'command', side_effect=interrupt_restore):
            with self.assertRaisesRegex(RuntimeError, 'restore failed'):
                installer.main()
        self.assertEqual(install_request.current()['phase'], 'repair_required')
        self.assertEqual(json.loads(backup_path.read_text()), backup)
        self.assertEqual(installer.main(), 0)
        self.assertEqual(install_request.current()['phase'], 'failed')
        self.assertFalse((self.state / 'installed.json').exists())
        self.assertNotIn('cron', json.loads((self.state / 'manifest.json').read_text()))
        self.assertFalse(marker.exists())

    def test_missing_and_damaged_installed_copies_are_repaired(self):
        from src.ops.scheduling import install_flow

        apply_plan(self.plan(), self.state)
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
        apply_plan(plan, self.state)
        self.assertEqual(self.plan()['differences'], {})
        self.assertEqual({file: file.read_bytes() for file in initial}, initial)

        # Rollback restores the actual prior copies, including absence.
        backup = json.loads((self.state / 'rollback.json').read_text())
        apply_plan(install_flow.rollback_plan(backup), self.state)
        self.assertEqual(bootstrap.read_bytes(), b'old copy')
        self.assertFalse(policy.exists())
        self.assertEqual(settings.read_bytes(), old_settings)

    def test_apply_fails_if_timer_stays_disabled(self):
        apply_plan(self.plan(), self.state)
        timer = 'learndl-watchdog.timer'
        def state(name):
            return {'ActiveState': 'inactive', 'UnitFileState': 'disabled'} if name == timer else {
                'ActiveState': 'active', 'UnitFileState': 'enabled'}
        with patch('src.ops.scheduling.installer.timer_state', side_effect=state):
            plan = self.plan()
            self.assertIn(timer + ' state', plan['differences'])
            with self.assertRaisesRegex(RuntimeError, 'Installation verification failed'):
                apply_plan(plan, self.state)
            self.assertNotEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'complete')

    def test_online_schedule_change_keeps_live_task_and_installed_bootstrap(self):
        import portalocker
        apply_plan(self.plan(), self.state)
        bootstrap = self.root / 'control/worker_bootstrap.py'
        original = (bootstrap.read_bytes(), bootstrap.stat().st_mtime_ns)
        self.config['schedules']['daily_update']['times'] = ['22:17']
        plan = self.plan()
        self.assertEqual(plan['impact']['mode'], 'config')
        with (self.root / 'control/gate.lock').open('r+') as running:
            portalocker.lock(running, portalocker.LOCK_SH)
            apply_plan(plan, self.state)
        self.assertEqual((bootstrap.read_bytes(), bootstrap.stat().st_mtime_ns), original)
        self.assertEqual(json.loads((self.state/'installed.json').read_text())['schedules']['daily_update']['times'], ['22:17'])
        self.assertTrue((self.state/'installed.json').is_symlink())

    def test_removing_backfill_schedule_retires_timers_and_preserves_manual_task(self):
        self.config['schedules']['rcquant_sec_backfill'] = {
            'task': 'rcquant_sec_backfill', 'days': 'daily', 'times': ['21:01'],
        }
        apply_plan(self.plan(), self.state)
        timers = ['learndl-schedule-rcquant_sec_backfill.timer', 'learndl-lane-rcquant_sec_backfill.timer']
        for name in timers:
            self.assertTrue((self.units / name).exists())
        del self.config['schedules']['rcquant_sec_backfill']
        apply_plan(self.plan(), self.state)
        for name in timers:
            self.assertFalse((self.units / name).exists())
            self.assertTrue((self.units / (name + '.learndl-disabled')).exists())
        installed = json.loads((self.state / 'installed.json').read_text())
        self.assertTrue(installed['tasks']['rcquant_sec_backfill']['enabled'])
        self.assertNotIn('rcquant_sec_backfill', installed['schedules'])

    def test_legacy_module_upgrade_and_rollback_preserve_ledger_and_locks(self):
        from src.ops.scheduling.autofix_store import Store
        from src.ops.scheduling.recovery import calendar_service_unit

        legacy = self.plan()
        for name, content in legacy['units'].items():
            if calendar_service_unit(name) == name:
                content = ''.join(line for line in content.splitlines(keepends=True) if not line.startswith('ExecStopPost='))
            legacy['units'][name] = content.replace('src.ops.', 'src.automation.')
        legacy['desktop_autostart'] = legacy['desktop_autostart'].replace(
            'src/ops/cli_recovery.py', 'src/automation/cli_recovery.py')
        apply_plan(copy.deepcopy(legacy), self.state)
        store = Store(self.root/'control')
        item = {'id': 'finished-before-move', 'script': 'scripts/repair.py', 'params': {}}
        store.register([item], 'old')
        store.update(item['id'], attempted=True, phase='success')
        store.enqueue('daily_update', 100)
        inode = (store.directory/'gate.lock').stat().st_ino
        apply_plan(self.plan(), self.state)
        saved = json.loads((self.state/'rollback.json').read_text())
        self.assertEqual(saved['manifest']['units'], legacy['units'])
        apply_plan(copy.deepcopy(legacy), self.state)
        finished = store.get(item['id'])
        if not isinstance(finished, dict):
            raise AssertionError('missing finished fix')
        self.assertEqual(finished['phase'], 'success')
        self.assertEqual(store.scheduled(), [('daily_update:100', 'daily_update')])
        self.assertEqual((store.directory/'gate.lock').stat().st_ino, inode)
        for name, content in legacy['units'].items():
            self.assertEqual((self.units/name).read_text(), content)

    def test_partial_install_resume_preserves_original_backup(self):
        execute = self.execute
        failed = False

        def fail_once(argv, **kwargs):
            nonlocal failed
            if argv[:2] == ['sudo', 'install'] and not failed:
                failed = True
                raise RuntimeError('simulated installation interruption')
            return execute(argv, **kwargs)

        with patch('src.ops.scheduling.installer.command', side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, 'interruption'):
                apply_plan(self.plan(), self.state)
        self.assertEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'paused')
        apply_plan(self.plan(), self.state)
        self.assertEqual(json.loads((self.state / 'transaction.json').read_text())['phase'], 'complete')
        self.assertIsNone(json.loads((self.state / 'rollback.json').read_text())['config'])

    def test_rollback_after_desktop_written_but_activation_failed(self):
        execute = self.execute
        def fail_activate(argv, **kwargs):
            if argv[:3] == ['sudo', 'systemctl', 'daemon-reload']:
                raise RuntimeError('activation interrupted')
            return execute(argv, **kwargs)
        with patch('src.ops.scheduling.installer.command', side_effect=fail_activate):
            with self.assertRaisesRegex(RuntimeError, 'activation interrupted'):
                apply_plan(self.plan(), self.state)
        self.assertTrue((self.root / 'autostart/learndl.desktop').exists())
        backup = json.loads((self.state / 'rollback.json').read_text())
        rollback = {'config': backup['config'], 'units': backup['manifest']['units'],
                    'conflicts': {}, 'global_conflicts': [], 'report': {},
                    'desktop_autostart': backup.get('desktop_autostart')}
        apply_plan(rollback, self.state)
        self.assertFalse((self.root / 'autostart/learndl.desktop').exists())


class RunnerTest(unittest.TestCase):
    def scheduling_runtime(self, root):
        # These runner tests use an isolated, already verified installation.
        directory = root / 'scheduling'
        directory.mkdir()
        with version_patch.code_lease(directory) as fd:
            version_patch.initialize(root)
            version_patch.apply_pending(ROOT, root, pass_fds=(fd,), notify=MagicMock(), baseline=version_patch.code_version(ROOT))
        return patch('src.ops.scheduling.runner.runtime_dir', return_value=directory)

    def test_real_runner_registers_and_releases_lock(self):
        from src.ops.scheduling.runner import run
        from src.proj.util.script.script_lock import ScriptLockMultiple
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(ROOT / 'configs/automation', 'mengkjin-server')
            directory = root / 'scripts/1_autorun'
            directory.mkdir(parents=True)
            shutil.copyfile(ROOT / 'tests/automation/fixtures/scheduler_probe.py', directory / '93_daily_update.py')
            with self.scheduling_runtime(root), \
                 patch('src.ops.scheduling.runner.installed_config', return_value=config), \
                 patch('src.ops.scheduling.run_store.runtime_dir', return_value=root), \
                 patch.object(ScriptLockMultiple, 'LOCK_DIR', root / 'locks'), \
                 patch('src.ops.scheduling.runner.resolve_entrypoint', side_effect=lambda name, _: resolve_entrypoint(name, root)):
                self.assertEqual(run('daily_update'), 0)
                store = RunStore(root / 'runs.sqlite')
                records = store.active()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]['returncode'], 0)
                self.assertLessEqual(records[0]['registered_at'], records[0]['started_at'])
                self.assertLessEqual(records[0]['started_at'], records[0]['exited_at'])
                self.assertEqual(records[0]['launch']['base_version'], version_patch.code_version(ROOT))
                self.assertEqual(records[0]['timeout_seconds'], 43200)
                inspect_timeouts(store)
                self.assertFalse(store.active())
                with ScriptLockMultiple('daily_update', 1, timeout=1, wait_time=2):
                    pass

    def test_locked_skip_does_not_start_or_register_process(self):
        from src.ops.scheduling.runner import run
        from src.proj.util.script.script_lock import ScriptLockMultiple
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(ROOT / 'configs/automation', 'mengkjin-server')
            config['tasks']['daily_update']['overlap'] = 'skip'
            with self.scheduling_runtime(root), \
                 patch('src.ops.scheduling.runner.installed_config', return_value=config), \
                 patch.object(ScriptLockMultiple, 'LOCK_DIR', root / 'locks'), \
                 patch('src.ops.scheduling.runner.subprocess.Popen') as start:
                with ScriptLockMultiple('daily_update', 1, timeout=1):
                    self.assertEqual(run('daily_update'), 0)
                start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
