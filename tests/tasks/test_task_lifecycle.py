"""Regressions for task observations, submission, stop, and history."""
from pathlib import Path
import shlex
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import psutil

from src.proj import PATH
from src.proj.util.script.task_journal import save_journal
from src.ops.tasks.script import ScriptRunner
from src.ops.tasks.task import TaskDatabase, TaskItem, TaskQueue, TaskSubmissionConflict


class TaskDatabaseStartupTest(unittest.TestCase):
    def test_fresh_machine_creates_database_directory_only_on_open(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory = root / "machine" / "app_db"
        self.enterContext(patch.object(PATH, "app_db", directory))
        path = TaskDatabase.get_db_path()
        self.assertEqual(path, directory / "interactive_tasks.db")
        self.assertFalse(directory.exists())
        TaskDatabase().new_queue("first", exist_ok=False)
        self.assertTrue(path.is_file())
        self.assertEqual(TaskDatabase().get_queue_tasks("first"), [])


class TaskLifecycleTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(PATH, "runtime", root / "runtime"))
        self.enterContext(patch.object(TaskDatabase, "get_db_path", return_value=root / "tasks.db"))
        self.enterContext(patch("src.ops.scheduling.run_store.timeout_override", return_value={}))
        self.db = TaskDatabase()
        self.task = TaskItem(str(PATH.scpt / "fixture.py"), create_time=789.0, status="running",
                             pid=891234, start_time=790.0).set_task_db(self.db)
        self.task.dump()
        self.db.new_queue("fixture", exist_ok=True)
        self.db.add_queue_task("fixture", self.task.id)
        self.enterContext(patch.object(TaskItem, "get_crash_protector", return_value=[]))

    def test_same_second_leaves_original_task_and_queue(self):
        duplicate = TaskItem(self.task.script, create_time=789.99, cmd="duplicate").set_task_db(self.db)
        self.assertEqual(duplicate.id, self.task.id)
        with self.assertRaisesRegex(TaskSubmissionConflict, "already exists"):
            duplicate.dump()
        saved = self.db.get_queue_tasks("fixture")
        self.assertEqual([(t.id, t.cmd, t.status) for t in saved], [(self.task.id, "", "running")])

    def test_ui_and_watchdog_share_abnormal_exit(self):
        with patch.object(TaskDatabase, "_recorded_process_stopped", return_value=True):
            self.assertEqual(self.task.refresh()["status"], "killed")
            self.assertFalse(self.db.reconcile_stopped_tasks())
        self.assertEqual(self.db.check_task_status(self.task.id), "killed")

    def test_persisted_completion_beats_ui_process_observation(self):
        with patch.object(TaskDatabase, "_recorded_process_stopped", return_value=True):
            save_journal(self.task.id, "completion", {"status": "complete", "exit_code": 0, "end_time": 800.0})
            self.assertEqual(self.task.refresh()["status"], "complete")
            self.assertFalse(self.db.reconcile_stopped_tasks())
        self.assertEqual(self.db.check_task_status(self.task.id), "complete")

    def test_ui_cannot_overwrite_completion_recorded_during_pid_probe(self):
        def late_completion(task):
            self.db.persist_completion(task.id, status="complete", exit_code=0, end_time=800.0)
            return True

        with patch.object(TaskDatabase, "_recorded_process_stopped", side_effect=late_completion):
            self.assertEqual(self.task.refresh()["status"], "complete")
        self.assertEqual(self.db.check_task_status(self.task.id), "complete")

    def test_active_history_rejection_preserves_queue_and_failed_stop_preserves_record(self):
        with (patch.object(TaskDatabase, "_recorded_process_stopped", return_value=False),
              patch("src.ops.tasks.item.psutil.Process", side_effect=psutil.AccessDenied(891234))):
            queue = TaskQueue("fixture", task_db=self.db)
            self.assertFalse(self.task.kill())
            with self.assertRaisesRegex(ValueError, "still active"):
                queue.remove(self.task, force=True)
            with self.assertRaisesRegex(ValueError, "Active tasks remain"):
                queue.clear()
            self.assertIn(self.task, queue)
        self.assertEqual(self.db.check_task_status(self.task.id), "running")
        self.assertEqual([task.id for task in self.db.get_queue_tasks("fixture")], [self.task.id])

    def test_stop_does_not_signal_a_pid_reused_within_a_minute(self):
        with (patch.object(TaskDatabase, "_recorded_process_stopped", return_value=False),
              patch("src.ops.tasks.item.psutil.Process") as process):
            process.return_value.create_time.return_value = 791.0
            self.assertFalse(self.task.kill())
            process.return_value.terminate.assert_not_called()
        self.assertEqual(self.db.check_task_status(self.task.id), "running")

    def test_pidless_pending_launch_is_not_reported_stopped(self):
        self.db.update_task(self.task.id, status="starting", pid=None, start_time=None)
        self.task.reload()
        with patch("src.ops.tasks.item.psutil.Process") as process:
            self.assertFalse(self.task.kill())
            process.assert_not_called()
        self.assertEqual(self.db.check_task_status(self.task.id), "starting")

    def test_clear_reconciles_stale_rows_outside_the_loaded_queue(self):
        with patch.object(TaskDatabase, "_recorded_process_stopped", return_value=True):
            queue = TaskQueue("empty", task_db=self.db)
            queue.clear()
        self.assertIsNone(self.db.get_task(self.task.id))

    def test_queue_delist_retains_history_and_delete_does_not_stop_process(self):
        self.db.update_task(self.task.id, status="complete", end_time=800.0)
        queue = TaskQueue("fixture", task_db=self.db)
        queue.delist(self.task)
        self.assertEqual(self.db.check_task_status(self.task.id), "complete")
        self.assertFalse(self.db.get_queue_tasks("fixture"))
        with patch.object(TaskItem, "kill") as stop:
            queue.remove(self.task, force=True)
        stop.assert_not_called()
        self.assertIsNone(self.db.get_task(self.task.id))

    def test_submission_rolls_back_record_when_queue_link_fails(self):
        item = TaskItem(str(PATH.scpt / 'script with spaces.py'), create_time=801.0, cmd='ready')
        with patch.object(TaskDatabase, '_recorded_process_stopped', return_value=False):
            queue = TaskQueue('fixture', task_db=self.db)
        with self.db.conn_handler as (_, cursor):
            cursor.execute("""CREATE TRIGGER reject_link BEFORE INSERT ON task_queues
                              BEGIN SELECT RAISE(ABORT, 'test queue failure'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'test queue failure'):
            item.register(queue)
        self.assertIsNone(self.db.get_task(item.id))
        self.assertNotIn(item.id, queue.queue)
        with self.db.conn_handler as (_, cursor):
            cursor.execute('DROP TRIGGER reject_link')
        item.register(queue)
        saved = self.db.get_task(item.id)
        assert saved is not None
        self.assertEqual(saved.cmd, 'ready')
        self.assertIs(item.queue, queue)
        self.assertIn(item.id, queue.queue)

    def test_late_metadata_for_deleted_history_cannot_create_orphan_rows(self):
        absent = 'absent.py@999'
        self.db.update_task(absent, backend_updated=True, exit_files=['lost.log'])
        self.assertNotIn(absent, self.db.get_backend_updated_tasks())
        with self.db.conn_handler as (_, cursor):
            cursor.execute('SELECT 1 FROM task_exit_files WHERE task_id = ?', (absent,))
            self.assertIsNone(cursor.fetchone())
        with self.assertRaises(KeyError):
            self.db.check_task_status(absent)

    def test_admin_overwrite_rejects_active_execution(self):
        with self.assertRaisesRegex(TaskSubmissionConflict, 'active'):
            self.db.new_task(self.task, overwrite=True)
        self.assertEqual(self.db.check_task_status(self.task.id), 'running')

    def test_recorder_rejects_missing_task_before_running_the_script(self):
        from src.ops.tasks.recorder import BackendTaskRecorder

        recorder = BackendTaskRecorder(task_id='missing.py@123', parse_cli=False)
        recorder.task_db = self.db
        with self.assertRaisesRegex(KeyError, 'No persisted task'):
            recorder.__enter__()
        self.assertIsNone(self.db.get_task('missing.py@123'))

    def test_preview_command_registers_a_new_execution_when_copied(self):
        from src.ops.tasks.recorder import BackendTaskRecorder

        runner = ScriptRunner.from_key('1_autorun/3_rollback_update.py')
        argv = shlex.split(runner.preview_cmd(rollback_date=20240102, mode='os'))
        self.assertNotIn('--task_id', argv)
        script = str(runner.script)
        with (patch.object(sys.modules['__main__'], '__file__', script),
              patch.object(sys, 'argv', argv[argv.index(script):]),
              BackendTaskRecorder() as recorder):
            self.assertEqual(recorder.params['rollback_date'], 20240102)
            self.assertEqual(self.db.check_task_status(recorder.task_id), 'running')
        self.assertEqual(self.db.check_task_status(recorder.task_id), 'complete')

    def test_pipeline_can_submit_without_a_queue(self):
        runner = ScriptRunner.from_key('1_autorun/3_rollback_update.py')
        task = runner.build_task(rollback_date=20240102, mode='os')
        saved = self.db.get_task(task.id)
        assert saved is not None
        self.assertIn('--rollback_date 20240102', saved.cmd)
        self.assertEqual(saved.status, 'starting')
        self.assertEqual([item.id for item in self.db.get_queue_tasks('fixture')], [self.task.id])
