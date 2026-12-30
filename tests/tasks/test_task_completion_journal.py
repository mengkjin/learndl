"""Task finalization survives SQLite contention without losing timeout precedence."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.proj import PATH
from src.ops.tasks.task import TaskDatabase, TaskItem
from src.ops.scheduling.run_store import RunStore
from src.proj.util.script.task_journal import journal_path, read_journal, save_journal

__all__ = ['CompletionJournalTest']


class CompletionJournalTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(PATH, 'runtime', self.root / 'runtime'))
        self.enterContext(patch.object(TaskDatabase, 'get_db_path', return_value=self.root / 'tasks.db'))
        self.enterContext(patch('src.ops.scheduling.run_store.runtime_dir', return_value=self.root))
        self.db = TaskDatabase()
        self.task = TaskItem(str(PATH.scpt / 'train.py'), cmd='python train.py', create_time=123,
                             status='running', pid=999999, start_time=123)
        self.db.new_task(self.task)
        self.enterContext(patch.object(TaskDatabase, '_recorded_process_stopped', return_value=True))
        self.enterContext(patch.object(TaskItem, 'get_crash_protector', return_value=[]))

    def recorded(self):
        task = self.db.get_task(self.task.id)
        assert task is not None
        return task

    def test_completed_daily_skip_survives_repeated_forced_successes(self):
        from src.ops.tasks.recorder import BackendTaskRecorder
        from src.ops.tasks.autorun import AutoRunTask
        from src.proj.util.script.task_record import TaskRecorder
        self.enterContext(patch.object(TaskRecorder, 'get_db_path', return_value=self.root / 'autorun.db'))
        ledger = TaskRecorder('autorun', 'daily_update', '20261129')
        for _ in range(2):
            ledger.mark_finished()
        job = AutoRunTask('daily_update', '20261129', source='bash', forfeit_if_done=True, email=True)
        self.enterContext(patch.object(job, 'catchers'))
        self.enterContext(patch.object(job, 'set_verbosity'))
        self.enterContext(patch.object(job, 'set_debug_mode'))
        mail = self.enterContext(patch('src.proj.util.web.emailer.Email.send', return_value=True))
        archive = self.enterContext(patch('src.proj.util.web.emailer.Email.archive_only'))
        business = Mock()
        backend = BackendTaskRecorder(task_id=self.task.id, parse_cli=False)
        backend.task_db = self.db
        with patch.object(TaskRecorder, 'mark_finished') as completed, patch.object(TaskRecorder, 'mark_failed') as failed:
            backend(job(business))()
            business.assert_not_called()
            mail.assert_not_called()
            archive.assert_called_once()
            self.assertTrue(archive.call_args.args[0].startswith('Skipped - Daily Update'))
            self.assertIn('daily_update_20261129: already completed', archive.call_args.args[1])
            self.assertEqual(archive.call_args.kwargs['attachments'], [])
            completed.assert_not_called()
            failed.assert_not_called()
        task = self.recorded()
        self.assertEqual(task.status, 'skipped')
        self.assertEqual(task.exit_code, 0)
        self.assertIn('already completed', task.exit_message or '')
        self.assertFalse(task.exit_error)

        forced = backend(job(business))(forfeit_if_done=False)
        mail.assert_called_once()
        self.assertEqual((forced.execution_status, forced.exit_code), ('Success', 0))
        self.assertEqual(self.recorded().status, 'complete')
        self.assertFalse(self.recorded().exit_message)
        self.assertTrue(ledger.is_finished())
        self.assertEqual(backend(job(business))().execution_status, 'Skipped')
        business.assert_called_once()

    def test_managed_script_result_is_available_before_archive_and_survives_archive_failure(self):
        import os
        from src.ops.tasks.recorder import BackendTaskRecorder
        from src.api.task_monitor.core import TaskMonitorRepository
        from src.ops.scheduling import recovery, process_scope, run_store, runtime
        from src.proj.util.script import ScriptResult, TaskRecorder
        from src.ops.tasks import AutoRunTask

        self.enterContext(patch.object(TaskRecorder, 'get_db_path', return_value=self.root / 'autorun.db'))
        store = RunStore(self.root / 'scheduling' / 'runs.sqlite')
        run: dict = dict(id='model-run', task='production_model_update', phase='running', pid=os.getpid(),
                   started_at=1, schedule_config={'entrypoint': 'production_model_update'})
        store.put(run)
        store.link(self.task.id, run['id'])
        self.enterContext(patch.object(recovery, 'RunStore', return_value=store))
        self.enterContext(patch.object(run_store, 'RunStore', return_value=store))
        self.enterContext(patch.dict(os.environ, LEARNDL_MANAGED_RUN=run['id']))
        job = AutoRunTask('production_model_update', email=True)
        self.enterContext(patch.object(job, 'catchers'))
        self.enterContext(patch.object(job, 'set_verbosity'))
        self.enterContext(patch.object(job, 'set_debug_mode'))
        backend = BackendTaskRecorder(task_id=self.task.id, parse_cli=False)
        backend.task_db = self.db
        reason = 'No production models are due for training.'

        def failed_archive(*args, **kwargs):
            self.assertEqual(recovery.evidence(store, run['id'])['calendar_result'],
                             {'status': 'Skipped', 'reason': reason})
            raise OSError('Archive unavailable')

        with patch('src.proj.util.web.emailer.Email.archive_only', side_effect=failed_archive) as archive:
            result = backend(job(lambda **_: ScriptResult.skipped(reason)))()
            archive.assert_called_once()
        self.assertEqual(result.exit_code, 0)
        self.assertEqual((self.recorded().status, self.recorded().exit_message), ('skipped', reason))

        store.put(dict(run, returncode=0))
        with patch.object(process_scope, 'members', return_value=[]):
            runtime.inspect_timeouts(store, now=200)
        repo = TaskMonitorRepository(self.db.get_db_path(), self.root, autofix_path=self.root / 'no-autofix')
        parent, = repo.list_tasks(window='history', statuses={'skipped'}).tasks
        self.assertEqual(parent.status, 'skipped')
        self.assertEqual(repo.status_counts(window='history')['skipped'], 1)
        detail = repo.get_task(parent.task_id)
        assert detail is not None
        self.assertEqual(detail.exit_message, reason)

    def test_deferred_is_paused_and_disabled_skip_is_quiet(self):
        from src.ops.tasks.recorder import BackendTaskRecorder
        from src.proj import Logger
        from src.proj.util.script import ScriptResult, TaskRecorder
        from src.ops.tasks import AutoRunTask

        self.enterContext(patch.object(TaskRecorder, 'get_db_path', return_value=self.root / 'autorun.db'))
        job = AutoRunTask('result', email=False)
        self.enterContext(patch.object(job, 'catchers'))
        self.enterContext(patch.object(job, 'set_verbosity'))
        self.enterContext(patch.object(job, 'set_debug_mode'))
        backend = BackendTaskRecorder(task_id=self.task.id, parse_cli=False)
        backend.task_db = self.db
        with (patch('src.proj.util.web.emailer.Email.send') as send,
              patch('src.proj.util.web.emailer.Email.archive_only') as archive):
            self.assertEqual(backend(job(lambda **_: ScriptResult.skipped('Current')))().exit_code, 0)
            self.assertEqual(self.recorded().status, 'skipped')
            archive.assert_called_once()
            self.assertEqual(backend(job(lambda **_: ScriptResult.deferred('Waiting')))().exit_code, 75)
            self.assertEqual((self.recorded().status, self.recorded().exit_message), ('paused', 'Waiting'))
            archive.assert_called_once()
            send.assert_not_called()

        def false_skip(**kwargs):
            Logger.conclude('Required work failed', level='error')
            return ScriptResult.skipped('Current')

        self.assertEqual(backend(job(false_skip))().exit_code, 1)
        self.assertEqual(self.recorded().status, 'error')
        self.assertIn('Required work failed', self.recorded().exit_error or '')

    def test_real_exclusive_lock_defers_and_replays_completion(self):
        store = RunStore(self.root / 'runs.sqlite')
        lock = store.connect()
        try:
            lock.execute('BEGIN EXCLUSIVE')
            self.db.persist_completion(self.task.id, status='complete', end_time=200.0)
            self.assertEqual(self.recorded().status, 'running')
            self.assertEqual(read_journal(self.task.id, 'completion')['status'], 'complete')
        finally:
            lock.rollback()
            lock.close()
        self.db.reconcile_stopped_tasks()
        self.assertEqual(self.recorded().status, 'complete')
        self.assertFalse(journal_path(self.task.id, 'completion').exists())

    def test_pending_completion_does_not_become_killed_while_busy(self):
        save_journal(self.task.id, 'completion', {'status': 'error', 'exit_error': 'original failure'})
        with patch.object(self.db, 'update_task', side_effect=sqlite3.OperationalError('database is locked')):
            self.assertEqual(self.db.reconcile_stopped_tasks(), {})
        self.db.reconcile_stopped_tasks()
        self.assertEqual(self.recorded().exit_error, 'original failure')

    def test_timeout_wins_over_saved_success(self):
        store = RunStore(self.root / 'runs.sqlite')
        store.put({'id': 'run', 'phase': 'killed', 'finished_at': 199.0, 'kill_at': 198, 'timeout_seconds': 60})
        store.link(self.task.id, 'run')
        save_journal(self.task.id, 'completion', {'status': 'complete', 'end_time': 200.0})
        self.db.reconcile_stopped_tasks()
        self.assertEqual(self.recorded().status, 'killed')
        self.assertEqual(self.recorded().exit_code, -9)

    def test_recorder_completion_wins_during_watchdog_inspection(self):
        report = self.root / 'result.html'
        report.touch()

        def finish(task):
            self.db.persist_completion(task.id, status='complete', end_time=200.,
                                       exit_code=0, exit_files=[report])
            return True

        with patch.object(self.db, '_recorded_process_stopped', side_effect=finish):
            self.assertEqual(self.db.reconcile_stopped_tasks(), {})
        task = self.recorded()
        self.assertEqual((task.status, task.end_time, task.exit_code), ('complete', 200., 0))
        self.assertEqual(task.exit_files, [str(report)])
        self.assertFalse(self.db.get_killed_tasks_since(0))

    def test_recorder_journal_written_during_probe_is_replayed(self):
        def finish(task):
            save_journal(task.id, 'completion', {'status': 'error', 'exit_error': 'recorder failure'})
            return True

        with patch.object(self.db, '_recorded_process_stopped', side_effect=finish):
            self.db.reconcile_stopped_tasks()
        self.assertFalse(self.db.get_killed_tasks_since(0))
        self.db.reconcile_stopped_tasks()
        self.assertEqual(self.recorded().exit_error, 'recorder failure')

    def test_html_recovered_without_crash_file_and_no_cross_task_match(self):
        html = self.root / 'report.html'
        html.write_text('task log')
        save_journal('different-task', 'outputs', {'exit_files': [str(html)]})
        self.assertEqual(read_journal(self.task.id, 'outputs'), {})
        save_journal(self.task.id, 'outputs', {'exit_files': [str(html), str(self.root / 'missing.html')]})
        self.db.reconcile_stopped_tasks()
        task = self.recorded()
        self.assertEqual(task.exit_files, [str(html)])
        self.assertIn('registered task output', task.exit_error or '')

    def test_catcher_registers_html_before_crash_cleanup(self):
        from src.proj.util.catcher import HtmlCatcher
        from src.ops.tasks.autorun import AutoRunCatchers

        html = self.root / 'report.html'
        html.write_text('complete log')
        catcher = Mock(spec=HtmlCatcher)
        catcher.export_file_list = [html]
        catcher.__exit__ = Mock()
        cleanup = Mock()
        cleanup.__exit__ = Mock(side_effect=lambda *args: self.assertEqual(
            read_journal(self.task.id, 'outputs')['exit_files'], [str(html)]))
        group = AutoRunCatchers(self.task.id, warning_catcher=False)
        group.catchers = [cleanup, catcher]
        group.exit(None, None, None)
        self.db.persist_completion(self.task.id, status='complete')
        self.assertEqual(self.recorded().exit_files, [str(html)])

    def test_non_lock_errors_are_not_hidden(self):
        with patch.object(self.db, '_update_task_once', side_effect=sqlite3.OperationalError('no such table')) as update:
            with self.assertRaisesRegex(sqlite3.OperationalError, 'no such table'):
                self.db.persist_completion(self.task.id, status='complete')
        self.assertEqual(update.call_count, 1)
        self.assertTrue(journal_path(self.task.id, 'completion').exists())

    def test_transient_lock_retries_and_retains_output_metadata(self):
        with patch.object(self.db, '_update_task_once', side_effect=[sqlite3.OperationalError('database is locked'), None]) as write:
            self.db.update_task(self.task.id, status='complete', exit_files=['report.html'])
        self.assertEqual(write.call_count, 2)
        self.assertEqual(write.call_args.kwargs['exit_files'], ['report.html'])
