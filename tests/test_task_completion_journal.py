"""Task finalization survives SQLite contention without losing timeout precedence."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.proj import PATH
from src.api.util.backend.task import TaskDatabase, TaskItem
from src.automation.scheduling.runtime import RunStore
from src.proj.util.script.task_journal import journal_path, read_journal, save_journal

__all__ = ['CompletionJournalTest']


class CompletionJournalTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(PATH, 'runtime', self.root / 'runtime'))
        self.enterContext(patch.object(TaskDatabase, 'get_db_path', return_value=self.root / 'tasks.db'))
        self.enterContext(patch('src.automation.scheduling.runtime.runtime_dir', return_value=self.root))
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
        from src.api.util.backend.recorder import BackendTaskRecorder
        from src.proj.util.script.autorun import AutoRunTask
        from src.proj.util.script.task_record import TaskRecorder
        self.enterContext(patch.object(TaskRecorder, 'get_db_path', return_value=self.root / 'autorun.db'))
        ledger = TaskRecorder('autorun', 'daily_update', '20261129')
        for _ in range(2):
            ledger.mark_finished()
        job = AutoRunTask('daily_update', '20261129', source='bash', forfeit_if_done=True)
        self.enterContext(patch.object(job, 'catchers'))
        self.enterContext(patch.object(job, 'set_verbosity'))
        self.enterContext(patch.object(job, 'set_debug_mode'))
        mail = self.enterContext(patch.object(job, 'send_email'))
        business = Mock()
        backend = BackendTaskRecorder(task_id=self.task.id, parse_cli=False)
        backend.task_db = self.db
        with patch.object(TaskRecorder, 'mark_finished') as completed, patch.object(TaskRecorder, 'mark_failed') as failed:
            backend(job(business))()
            business.assert_not_called()
            mail.assert_not_called()
            completed.assert_not_called()
            failed.assert_not_called()
        task = self.recorded()
        self.assertEqual(task.status, 'skipped')
        self.assertIn('already completed', task.exit_message or '')
        self.assertFalse(task.exit_error)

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
        from src.proj.util.script.autorun import AutoRunCatchers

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
