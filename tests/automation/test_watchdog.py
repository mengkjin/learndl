"""Tests for watchdog task inspection and lifecycle recovery."""
from __future__ import annotations

__all__ = [
    'TaskWatchdogTest',
]

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from src.automation.watchdog import JobResult, WatchdogJob, run_watchdog
from src.api.util.backend.task import TaskDatabase, TaskItem
from src.proj import PATH


class _FakeTaskDatabase:
    def __init__(self, changed: dict[str, dict[str, Any]], tasks: dict[str, TaskItem]) -> None:
        self.changed = changed
        self.tasks = tasks
        self.due_crash_logs: list[tuple[str, Path]] = []

    def reconcile_stopped_tasks(self) -> dict[str, dict[str, Any]]:
        changed, self.changed = self.changed, {}
        return changed

    def get_task(self, task_id: str) -> TaskItem | None:
        return self.tasks.get(task_id)

    def get_killed_tasks_since(self, since: float) -> list[TaskItem]:
        return [task for task in self.tasks.values() if task.status == 'killed' and task.end_time and task.end_time >= since]

    def recovered_crash_logs_due(self) -> list[tuple[str, Path]]:
        return self.due_crash_logs

    def prune_recovered_crash_logs(self, *, cached_paths: set[Path]) -> list[Path]:
        return list(cached_paths)


class TaskWatchdogTest(unittest.TestCase):
    def setUp(self) -> None:
        retry = patch('src.proj.util.web.emailer.Email.retry_pending', return_value={'status': 'complete'})
        self.retry_pending = retry.start()
        self.addCleanup(retry.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.state_path = Path(self.temp_dir.name) / 'state.json'
        for target in ('src.automation.scheduling.runtime.runtime_dir', 'src.automation.scheduling.config.runtime_dir'):
            patcher = patch(target, return_value=Path(self.temp_dir.name) / 'scheduling')
            patcher.start()
            self.addCleanup(patcher.stop)
        self.task = TaskItem(
            '/project/scripts/train.py', cmd='python train.py', create_time=1,
            status='killed', pid=123, start_time=100.0,
            exit_error='process disappeared', task_id='train.py@1',
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _run(self, database: _FakeTaskDatabase, sender: Any, *, now: float, **kwargs: Any) -> bool:
        return run_watchdog(
            task_db=database, units=[], state_path=self.state_path, email_sender=sender,
            now=now, **kwargs,
        )

    def test_cuda_incidents_survive_ticks_and_delivery_retries(self):
        from src.automation.scheduling import cuda_health
        from src.automation.watchdog import default_jobs

        jobs = default_jobs({'jobs': {'cuda_health': {'enabled': True, 'interval_seconds': 60}}})
        job = next(j for j in jobs if j.name == 'cuda_health')
        sender = MagicMock(side_effect=[False, True, True, True])
        with patch('src.automation.scheduling.autofix.recorded_task_blocker', return_value=None), \
             patch('src.automation.scheduling.auxiliary.runtime_dir', return_value=Path(self.temp_dir.name)), \
             patch.object(cuda_health.MACHINE, 'cuda_server', True), \
             patch.object(cuda_health, '_probe', side_effect=[(True, ''), (False, 'driver lost'), (False, 'driver lost'), (True, ''), (True, ''), (False, 'driver lost')]):
            for _ in range(6):
                job.runner(MagicMock())
            self.assertFalse(cuda_health.deliver(sender))
            self.assertTrue(cuda_health.deliver(sender))
            self.assertTrue(cuda_health.deliver(sender))
        calls = sender.call_args_list
        self.assertEqual([call.args[0].split()[-1] for call in calls], ['Failed', 'Failed', 'Recovered', 'Failed'])
        ids = [call.kwargs['delivery_id'] for call in calls]
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(len(set(ids)), 3)
        body = calls[1].args[1]
        self.assertLess(body.index('sudo nvidia-smi --gpu-reset -i 0'), body.index('重启服务器'))
        self.assertLess(body.index('重启服务器'), body.index('apt purge'))

    def test_unknown_probe_preserves_gpu_incident_and_uses_task_center_idle(self):
        from src.automation.scheduling import cuda_health
        with (patch('src.automation.scheduling.auxiliary.runtime_dir', return_value=Path(self.temp_dir.name)),
              patch.object(cuda_health.MACHINE, 'cuda_server', True),
              patch.object(cuda_health, '_probe', side_effect=[
                  (False, 'driver'), (None, 'timeout'), (None, 'import'), (False, 'driver'), (True, '')]),
              patch('src.automation.scheduling.autofix.recorded_task_blocker', side_effect=['active', None]),
              patch.object(cuda_health, '_on_idle_cuda_failure') as idle):
            stats = [cuda_health.observe() for _ in range(5)]
            self.assertIs(stats[0]['task_center_idle'], False)
            self.assertIsNone(stats[1]['available'])
            self.assertIs(stats[3]['task_center_idle'], True)
            idle.assert_called_once()
            sender = MagicMock(return_value=True)
            self.assertTrue(cuda_health.deliver(sender))
            self.assertEqual([c.args[0].split('Server CUDA ')[1] for c in sender.call_args_list],
                             ['Failed', 'probe unavailable', 'probe restored', 'Recovered'])

    def test_probe_exit_codes_separate_driver_and_environment_errors(self):
        import subprocess
        from src.automation.scheduling import cuda_health
        with patch.object(cuda_health.subprocess, 'run') as run:
            for code, available in ((0, True), (42, False), (1, None), (-9, None)):
                run.return_value = subprocess.CompletedProcess([], code, '', 'probe detail')
                self.assertIs(cuda_health._probe()[0], available)
            run.side_effect = subprocess.TimeoutExpired('python', 20)
            self.assertIsNone(cuda_health._probe()[0])

    def test_cuda_job_migrates_old_snapshot_and_respects_disabled_job(self):
        from src.automation import watchdog
        options = {'jobs': {'task_lifecycle': {'enabled': True, 'interval_seconds': 60}}}
        with patch.object(watchdog.MACHINE, 'cuda_server', True):
            self.assertIn('cuda_health', [job.name for job in watchdog.default_jobs(options)])
            options['jobs']['cuda_health'] = {'enabled': False, 'interval_seconds': 60}
            self.assertNotIn('cuda_health', [job.name for job in watchdog.default_jobs(options)])

    def test_email_outbox_runs_each_minute_and_records_stats(self):
        db = _FakeTaskDatabase({}, {})
        sender = MagicMock(return_value=True)
        for now in (1000, 1030, 1060):
            self._run(db, sender, now=now)
        self.assertEqual(self.retry_pending.call_count, 2)
        stats = json.loads(self.state_path.read_text())['jobs']['email_outbox']['stats']
        self.assertEqual(stats['status'], 'complete')
        self.assertIn('pending', stats['mail_archive'])

    def test_email_outbox_old_config_and_explicit_disable(self):
        from src.automation.watchdog import default_jobs
        old = {'jobs': {'task_lifecycle': {'enabled': True, 'interval_seconds': 60}}}
        self.assertIn('email_outbox', [j.name for j in default_jobs(old)])
        old['jobs']['email_outbox'] = {'enabled': False, 'interval_seconds': 60}
        self.assertNotIn('email_outbox', [j.name for j in default_jobs(old)])
        self.assertEqual(default_jobs({'jobs': {}}), ())

    def test_email_retry_failure_does_not_block_other_jobs_or_send_alert(self):
        self.retry_pending.side_effect = OSError('outbox unavailable')
        db = _FakeTaskDatabase({}, {})
        sender = MagicMock(return_value=True)
        self.assertFalse(self._run(db, sender, now=1000))
        state = json.loads(self.state_path.read_text())
        self.assertIn('outbox unavailable', state['jobs']['email_outbox']['last_error'])
        self.assertEqual(state['jobs']['task_lifecycle']['stats']['reconciled_count'], 0)
        sender.assert_not_called()

    def test_newly_killed_task_sends_once_and_retries_delivery(self) -> None:
        db = _FakeTaskDatabase({'train.py@1': {'status': 'killed'}}, {'train.py@1': self.task})
        attempts = []

        def send(*args: Any, **kwargs: Any) -> bool:
            attempts.append(kwargs['delivery_id'])
            return len(attempts) > 1

        self.assertFalse(self._run(db, send, now=1_000))
        self.assertEqual(json.loads(self.state_path.read_text())['alerts']['pending_tasks'], ['train.py@1'])
        self.assertTrue(self._run(db, send, now=1_060))
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        self.assertEqual(json.loads(self.state_path.read_text())['alerts']['pending_tasks'], [])

    def test_cli_kill_uses_interactive_outbox_without_generic_duplicate(self) -> None:
        self.task.source = 'cli-reconstruct'
        db = _FakeTaskDatabase({'train.py@1': {'status': 'killed'}}, {'train.py@1': self.task})
        sender = MagicMock(return_value=True)
        with patch('src.api.task_monitor.interactive.maintain', return_value=True) as maintain:
            self.assertTrue(self._run(db, sender, now=1000))
        maintain.assert_called_once_with(db, sender)
        sender.assert_not_called()

    def test_python_error_does_not_generate_a_watchdog_email(self) -> None:
        """A recorder-finalised Python exception already uses the task email."""
        task = TaskItem(
            '/project/scripts/train.py', cmd='python train.py', create_time=1,
            status='error', pid=123, start_time=100.0, end_time=120.0,
            exit_error='Traceback (most recent call last): ...', task_id='train.py@1',
        )
        db = _FakeTaskDatabase({'train.py@1': {'status': 'error'}}, {'train.py@1': task})
        sender = MagicMock(return_value=True)

        self.assertTrue(self._run(db, sender, now=1_000))
        sender.assert_not_called()
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state['alerts']['pending_tasks'], [])
        self.assertEqual(state['jobs']['task_lifecycle']['stats']['reconciled_count'], 1)

    def test_unit_alert_resets_only_after_recovery(self) -> None:
        db = _FakeTaskDatabase({}, {})
        emails = 0
        active = False

        def check_unit(unit: str) -> tuple[bool, str]:
            return active, 'active' if active else 'failed'

        def send(*args: Any, **kwargs: Any) -> bool:
            nonlocal emails
            emails += 1
            return True

        for now in (1_000, 1_060):
            self.assertTrue(run_watchdog(
                task_db=db, units=['learndl-app.service'], state_path=self.state_path,
                email_sender=send, now=now, unit_checker=check_unit,
            ))
        self.assertEqual(emails, 1)
        active = True
        self.assertTrue(run_watchdog(
            task_db=db, units=['learndl-app.service'], state_path=self.state_path,
            email_sender=send, now=1_120, unit_checker=check_unit,
        ))
        active = False
        self.assertTrue(run_watchdog(
            task_db=db, units=['learndl-app.service'], state_path=self.state_path,
            email_sender=send, now=1_180, unit_checker=check_unit,
        ))
        self.assertEqual(emails, 2)

    def test_cache_job_is_due_every_fifteen_minutes_and_prewarms_before_pruning(self) -> None:
        db = _FakeTaskDatabase({}, {})
        db.due_crash_logs = [('task', Path('/tmp/crash.md'))]
        cache = MagicMock()
        cache.ensure_both.return_value = True
        cache.cleanup.return_value = {'remaining_bytes': 10}
        send = MagicMock(return_value=True)
        self.assertTrue(self._run(db, send, now=1_000, cache=cache))
        self.assertTrue(self._run(db, send, now=1_060, cache=cache))
        self.assertTrue(self._run(db, send, now=1_900, cache=cache))
        self.assertEqual(cache.ensure_both.call_count, 2)
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state['jobs']['task_monitor_cache']['stats']['prewarmed_crash_logs'], 1)

    def test_job_failure_is_recorded_without_blocking_other_jobs(self) -> None:
        db = _FakeTaskDatabase({}, {})
        runs: list[str] = []

        def broken(_: object) -> JobResult:
            raise RuntimeError('broken')

        def healthy(_: object) -> JobResult:
            runs.append('healthy')
            return JobResult(stats={'ok': True})

        jobs = (WatchdogJob('broken', 60, broken), WatchdogJob('healthy', 60, healthy))
        self.assertFalse(self._run(db, lambda *args, **kwargs: True, now=1_000, jobs=jobs))
        self.assertEqual(runs, ['healthy'])
        state = json.loads(self.state_path.read_text())
        self.assertIn('RuntimeError: broken', state['jobs']['broken']['last_error'])
        self.assertEqual(state['jobs']['healthy']['stats'], {'ok': True})

    def test_watchdog_state_migrates_legacy_alerts(self) -> None:
        self.state_path.write_text(json.dumps({'pending_tasks': ['train.py@1'], 'unit_alerted': {}}))
        db = _FakeTaskDatabase({}, {'train.py@1': self.task})
        self.assertTrue(self._run(db, lambda *args, **kwargs: True, now=1_000))
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state['version'], 2)
        self.assertIn('jobs', state)
        self.assertEqual(state['alerts']['pending_tasks'], [])

    def test_dead_active_record_is_killed_without_crash_file(self) -> None:
        database_path = Path(self.temp_dir.name) / 'tasks.db'
        with patch.object(TaskDatabase, 'get_db_path', return_value=database_path):
            database = TaskDatabase()
            task = TaskItem(str(PATH.scpt / 'train.py'), cmd='python train.py', create_time=2, status='running', pid=999_999, start_time=2)
            database.new_task(task)
            with patch('src.api.util.backend.task.process.check_status', return_value='complete'), patch.object(TaskItem, 'get_crash_protector', return_value=[]):
                changed = database.reconcile_stopped_tasks()
        self.assertEqual(changed[task.id]['status'], 'killed')

    def test_repeated_overlap_scan_does_not_repeat_successful_email(self) -> None:
        self.task.end_time = 1_000
        db = _FakeTaskDatabase({}, {'train.py@1': self.task})
        send = MagicMock(return_value=True)
        self.assertTrue(self._run(db, send, now=1_000))
        self.assertTrue(self._run(db, send, now=1_060))
        self.assertEqual(send.call_count, 1)

    def test_disabled_installed_jobs_do_not_fall_back(self) -> None:
        db = _FakeTaskDatabase({'train.py@1': {'status': 'killed'}}, {'train.py@1': self.task})
        config = {'watchdog': {'jobs': {}, 'units': [], 'tick_seconds': 60}}
        with patch('src.automation.scheduling.config.installed_config', return_value=config):
            self.assertTrue(self._run(db, MagicMock(return_value=True), now=1_000))
        self.assertEqual(db.changed, {'train.py@1': {'status': 'killed'}})
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state['jobs'], {})

    def test_lifecycle_cursor_does_not_follow_other_job_ticks(self) -> None:
        self.state_path.write_text(json.dumps({'jobs': {'task_lifecycle': {'last_success_at': 1_000, 'scan_through': 1_000}},
                                               'alerts': {'last_check_unix': 1_800}}))
        self.task.end_time = 1_500
        db = _FakeTaskDatabase({}, {'train.py@1': self.task})
        send = MagicMock(return_value=True)
        self.assertTrue(self._run(db, send, now=1_900))
        self.assertEqual(send.call_count, 1)


if __name__ == '__main__':
    unittest.main()
