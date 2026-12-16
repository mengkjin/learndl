"""Recovery regressions using isolated SQLite task stores."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, Thread
import subprocess
import sys
import unittest
from unittest.mock import patch

from src.ops.tasks.database import TaskDatabase
from src.ops.tasks.item import TaskItem
from src.proj import PATH
from src.proj.util.script.task_record import TaskRecorder


class TaskDatabaseRestoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'app_db', self.root))
        self.db = TaskDatabase()

    def _task(self, time: int, running: bool = False) -> TaskItem:
        task = TaskItem(
            str(PATH.scpt / 'sample.py'), create_time=time, status='running' if running else 'complete',
            exit_files=[str(self.root / 'output.html')],
        ).set_task_db(self.db)
        task.dump()
        return task

    def test_timestamped_backup_restores_tasks_queue_and_files(self):
        original = self._task(10)
        self.db.new_queue('research')
        self.db.add_queue_task('research', original.id)
        self.db.clear_database()
        backup, = self.db.get_backup_paths()
        later = self._task(20)

        self.db.restore_backup(backup)

        self.assertIsNotNone(self.db.get_task(original.id))
        self.assertIsNone(self.db.get_task(later.id))
        restored, = self.db.get_queue_tasks('research')
        self.assertEqual(restored.id, original.id)
        self.assertEqual(restored.exit_files, original.exit_files)
        self.assertTrue(backup.exists())
        pre_restore, = set(self.db.get_backup_paths()) - {backup}
        self.assertEqual(TaskDatabase.backup_stats(pre_restore)['task_count'], 1)

    def test_corrupt_wrong_database_and_live_active_task_leave_history(self):
        backup = self.db.conn_handler.backup()
        active = self._task(10, running=True)
        with self.assertRaisesRegex(ValueError, 'Active tasks remain'):
            self.db.restore_backup(backup)
        self.assertEqual(self.db.check_task_status(active.id), 'running')
        self.db.update_task(active.id, status='complete')
        corrupt = self.root / 'interactive_tasks_corrupt.db'
        corrupt.write_bytes(b'not a sqlite database')
        other = self.root / 'interactive_tasks_wrong.db'
        with sqlite3.connect(other) as conn:
            conn.execute('CREATE TABLE unrelated (id INTEGER)')
        for source, error in ((corrupt, sqlite3.DatabaseError), (other, ValueError)):
            with self.subTest(source=source.name), self.assertRaises(error):
                self.db.restore_backup(source)
        self.assertEqual(self.db.task_count(), 1)
        self.assertTrue(corrupt.exists())
        self.assertTrue(other.exists())

    def test_failure_while_writing_rolls_back_the_whole_database(self):
        old = self._task(10)
        backup = self.db.conn_handler.backup()
        self.db.clear_database()
        live = self._task(20)
        with self.db.conn_handler as (conn, _):
            conn.execute("""CREATE TRIGGER deny_restore BEFORE INSERT ON task_records
                            BEGIN SELECT RAISE(ABORT, 'restore interrupted'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'restore interrupted'):
            self.db.restore_backup(backup)
        reopened = TaskDatabase()
        self.assertIsNone(reopened.get_task(old.id))
        self.assertIsNotNone(reopened.get_task(live.id))
        self.assertTrue(backup.exists())

    def test_database_after_restore_process_exits_during_write_or_after_commit(self):
        old = self._task(10)
        backup = self.db.conn_handler.backup()
        self.db.clear_database()
        live = self._task(20)
        child = r"""
import os
import sys
from unittest.mock import patch

from src.proj.util.filesys.sqlite import DBConnHandler

handler = DBConnHandler(sys.argv[1])
connect = handler.get_connection

def connect_with_trace(*args, **kwargs):
    connection = connect(*args, **kwargs)
    if sys.argv[3] == 'during':
        def exit_before_insert(sql):
            if sql.startswith('INSERT INTO main."task_records"'):
                os._exit(44)
        connection.set_trace_callback(exit_before_insert)
    return connection

with patch.object(handler, 'get_connection', side_effect=connect_with_trace):
    handler.restore(sys.argv[2])
os._exit(45)
"""
        for timing, exit_code, expected, absent in (
            ('during', 44, live, old),
            ('after', 45, old, live),
        ):
            with self.subTest(timing=timing):
                result = subprocess.run(
                    [sys.executable, '-c', child, str(self.db.db_path), str(backup), timing],
                    cwd=PATH.main, capture_output=True, timeout=20,
                )
                self.assertEqual(result.returncode, exit_code, result.stderr)
                reopened = TaskDatabase()
                self.assertIsNotNone(reopened.get_task(expected.id))
                self.assertIsNone(reopened.get_task(absent.id))
                self.assertTrue(backup.exists())

    def test_snapshot_in_same_second_does_not_replace_existing_snapshot(self):
        with patch('src.proj.util.filesys.sqlite.datetime') as clock:
            clock.now.return_value = datetime(2026, 1, 1, 13)
            first = self.db.conn_handler.backup()
            self._task(10)
            second = self.db.conn_handler.backup()
        self.assertNotEqual(first, second)
        self.assertEqual(TaskDatabase.backup_stats(first)['task_count'], 0)
        self.assertEqual(TaskDatabase.backup_stats(second)['task_count'], 1)

    def test_writer_cannot_enter_between_validation_and_restore(self):
        self._task(10)
        backup = self.db.conn_handler.backup()
        checked, proceed = Event(), Event()
        errors: list[BaseException] = []
        validate = self.db._check_restore_status

        def pause_restore(conn: sqlite3.Connection) -> None:
            validate(conn)
            checked.set()
            if not proceed.wait(5):
                raise TimeoutError('test did not release restore')

        def restore() -> None:
            try:
                self.db.restore_backup(backup)
            except BaseException as error:
                errors.append(error)

        with patch.object(self.db, '_check_restore_status', side_effect=pause_restore):
            worker = Thread(target=restore)
            worker.start()
            try:
                self.assertTrue(checked.wait(5))
                with sqlite3.connect(self.db.db_path, timeout=0) as writer:
                    with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                        writer.execute('DELETE FROM task_records')
            finally:
                proceed.set()
                worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(self.db.task_count(), 1)

    def test_record_history_can_restore_groups_missing_from_current_schema(self):
        old = TaskRecorder('old_group', 'test', 'a')
        old.mark_finished(remark='saved')
        backup = old.conn_handler.backup()
        with old.conn_handler as (conn, _):
            conn.execute('DROP TABLE old_group')
            conn.execute('DELETE FROM task_meta')
        current = TaskRecorder('new_group', 'test', 'b')
        current.mark_finished()

        current.restore_backup(backup)

        self.assertTrue(old.is_finished())
        self.assertFalse(current.is_finished())
        info = old.get_task_info()
        self.assertIsNotNone(info)
        if info is not None:
            self.assertEqual(info['remark'], 'saved')
            self.assertIsInstance(datetime.fromisoformat(info['complete_time']), datetime)
        self.assertTrue(backup.exists())
