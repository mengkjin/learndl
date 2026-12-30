"""Task reservation and per-invocation identity at normal script entry points."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops.tasks.autorun import AutoRunTask
from src.ops.tasks.database import TaskDatabase, TaskSubmissionConflict
from src.ops.tasks.identity import submission_fingerprint
from src.ops.tasks.item import TaskItem
from src.ops.tasks.recorder import BackendTaskRecorder
from src.ops.tasks.script import ScriptRunner
from src.ops.tasks.script_tool import ScriptTool
from src.proj import PATH


class TaskSubmissionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'app_db', self.root))
        self.enterContext(patch.object(PATH, 'runtime', self.root / 'runtime'))
        self.enterContext(patch('src.ops.scheduling.run_store.timeout_override', return_value={}))
        self.second = 1797436800
        clock = self.enterContext(patch('src.ops.tasks.identity.datetime'))
        clock.now.return_value = datetime.fromtimestamp(self.second)
        self.db = TaskDatabase()

    def test_runner_reserves_id_before_building_command_and_keeps_queue_links(self):
        from src.ops.tasks.queue import TaskQueue

        runner = ScriptRunner.from_key('1_autorun/3_rollback_update.py')
        queue = TaskQueue('fixture', task_db=self.db)
        first = runner.build_task(queue, rollback_date=20240102, mode='os')
        with self.assertRaisesRegex(TaskSubmissionConflict, 'same effective parameters'):
            runner.build_task(queue, rollback_date='20240102', email=False, mode='os')
        second = runner.build_task(queue, rollback_date=20240103, mode='os')
        third = runner.build_task(queue, rollback_date=20240104, mode='os')
        self.assertEqual([first.id, second.id, third.id], [first.base_id, first.base_id + '@2', first.base_id + '@3'])
        self.assertEqual([task.id for task in self.db.get_queue_tasks('fixture')], [first.id, second.id, third.id])
        saved = TaskItem.load(second.id, self.db)
        self.assertEqual(shlex.split(saved.cmd)[-2:], ['--task_id', second.id])

        argv = shlex.split(second.cmd)
        with patch.object(sys, 'argv', ['rollback.py', *argv[argv.index('--rollback_date'):]]):
            recorder = BackendTaskRecorder()
        recorder.task_db = self.db
        with recorder:
            self.assertEqual(recorder.task_id, second.id)
        self.assertEqual(self.db.check_task_status(second.id), 'complete')
        self.assertEqual(self.db.check_task_status(first.id), 'starting')
        with self.assertRaisesRegex(TaskSubmissionConflict, 'already started or stopped'):
            recorder.__enter__()

    def test_script_tool_uses_effective_defaults_and_a_new_recorder_each_time(self):
        executed: list[tuple[int, str]] = []
        tool = ScriptTool('fixture')
        self.assertIsNot(tool.script_lock, tool.script_lock)
        script = PATH.scpt / 'fixture.py'

        @tool
        def job(value: int = 7) -> None:
            executed.append((value, tool.task_id))

        with (patch.object(sys.modules['__main__'], '__file__', str(script)),
              patch.object(sys, 'argv', [str(script)]),
              patch('src.ops.scheduling.maintenance_gate.script_permit', side_effect=nullcontext),
              patch('src.ops.scheduling.runner.inherited_lock', return_value=True),
              patch.object(AutoRunTask, '__call__', autospec=True) as autorun):
            autorun.side_effect = lambda task, fn: fn
            job()
            with self.assertRaisesRegex(TaskSubmissionConflict, 'same effective parameters'):
                job(value=7, email=False)
            job(value=8)
        base_id = f'fixture.py@{self.second}'
        self.assertEqual(executed, [(7, base_id), (8, base_id + '@2')])
        self.assertEqual(self.db.check_task_status(base_id), 'complete')
        self.assertEqual(self.db.check_task_status(base_id + '@2'), 'complete')
        self.assertEqual(tool.task_id, '')

    def test_direct_and_queued_calls_share_the_same_effective_parameters(self):
        runner = ScriptRunner.from_key('1_autorun/3_rollback_update.py')
        queued = runner.build_task(rollback_date=20240102, mode='os')

        @ScriptTool('fixture')
        def job(rollback_date=None, source_bundle=None, **kwargs):
            self.fail('a duplicate launch must not reach the script')

        with (patch.object(sys.modules['__main__'], '__file__', str(runner.script)),
              patch.object(sys, 'argv', [str(runner.script)]),
              patch('src.ops.scheduling.maintenance_gate.script_permit', side_effect=nullcontext),
              patch('src.ops.scheduling.runner.inherited_lock', return_value=True),
              self.assertRaisesRegex(TaskSubmissionConflict, 'same effective parameters') as conflict):
            job(rollback_date=20240102)
        self.assertIn(queued.id, str(conflict.exception))
        self.assertEqual(self.db.task_count(), 1)

    def test_processes_share_the_atomic_reservation(self):
        child = r"""
from pathlib import Path
import sys
import time

from src.ops.tasks.database import TaskDatabase, TaskSubmissionConflict
from src.ops.tasks.identity import submission_fingerprint
from src.ops.tasks.item import TaskItem
from src.proj import PATH
from unittest.mock import patch

directory, second, value, barrier = sys.argv[1:]
with patch.object(PATH, 'app_db', Path(directory)):
    db = TaskDatabase()
    while not Path(barrier).exists():
        time.sleep(.01)
    job = TaskItem(str(PATH.scpt / 'fixture.py'), create_time=float(second))
    try:
        db.new_task(job, fingerprint=submission_fingerprint({'value': int(value)}))
    except TaskSubmissionConflict:
        sys.exit(17)
"""
        barrier = self.root / 'ready'
        children = [
            subprocess.Popen(
                [sys.executable, '-c', child, str(self.root), str(self.second), str(value), str(barrier)],
                cwd=PATH.main, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ) for value in (1, 1, 2, 3)
        ]
        try:
            barrier.touch()
            results = []
            for process in children:
                _, stderr = process.communicate(timeout=20)
                self.assertIn(process.returncode, (0, 17), stderr)
                results.append(process.returncode)
        finally:
            for process in children:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        self.assertEqual(sorted(results), [0, 0, 0, 17])
        base_id = f'fixture.py@{self.second}'
        self.assertEqual(self.db.task_count(), 3)
        self.assertEqual(
            {task.id for task in self.db.get_tasks([base_id, base_id + '@2', base_id + '@3'])},
            {base_id, base_id + '@2', base_id + '@3'},
        )

    def test_old_backup_restores_without_submission_keys(self):
        task = TaskItem(str(PATH.scpt / 'fixture.py'), create_time=self.second, status='complete')
        self.db.new_task(task, fingerprint=submission_fingerprint({'value': 1}))
        backup = self.db.conn_handler.backup()
        with self.db.conn_handler.get_connection(backup) as connection:
            connection.execute('DROP TABLE task_submission_keys')
        self.db.clear_database()
        self.db.restore_backup(backup)
        self.assertEqual(TaskItem.load(task.id, self.db).id, task.base_id)
        late = TaskItem(task.script, create_time=self.second)
        with self.assertRaisesRegex(TaskSubmissionConflict, 'unrecorded parameters'):
            self.db.new_task(late, fingerprint=submission_fingerprint({'value': 2}))

    def test_autorun_names_and_keys_belong_to_their_instances(self):
        first = AutoRunTask('First job', '@value', value='A')
        second = AutoRunTask('Second job', '@value', value='B')
        self.assertEqual((first.task_name, first.task_key), ('first_job', 'a'))
        self.assertEqual((second.task_name, second.task_key), ('second_job', 'b'))
