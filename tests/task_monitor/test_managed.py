"""Tests for managed task launch, lifecycle tracking, and process ownership."""
from __future__ import annotations

__all__ = [
    'ManagedTests',
]
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from src.api.task_monitor.core import TaskMonitorRepository
from src.api.task_monitor.actions import kill_unavailable_reason
from tests.task_monitor.test_core import _create_database


class ManagedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = self.root / "tasks.db"
        self.runs = self.root / "scheduling/runs.sqlite"
        self.runs.parent.mkdir()
        with sqlite3.connect(self.runs) as db:
            db.executescript(
                "CREATE TABLE runs(id TEXT, data TEXT); CREATE TABLE task_links(task_id TEXT,run_id TEXT);"
            )
        self.repo = TaskMonitorRepository(self.db, self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, key, **kwargs):
        doc = dict(
            id=key,
            task="factor_sequence:" + key,
            owner="idle_worklist",
            phase="running",
            queued_at=1,
            started_at=2,
            **kwargs,
        )
        with sqlite3.connect(self.runs) as db:
            db.execute("INSERT INTO runs VALUES (?,?)", (key, json.dumps(doc)))

    def test_missing_script_database_still_shows_managed(self):
        self.add(
            "long", pid=12, process_created=1, log_path=str(self.root / "worker.log")
        )
        proc = Mock()
        proc.create_time.return_value = 999
        with patch("src.api.task_monitor.managed.psutil.Process", return_value=proc):
            page = self.repo.list_tasks(window="last_day", now=200000)
            self.assertEqual(page.total, 1)
            self.assertEqual(page.tasks[0].display_status, "stale")
            task = self.repo.get_task(page.tasks[0].task_id)
        assert task is not None
        self.assertEqual(task.exit_files, (self.root / "worker.log",))
        self.assertTrue(task.is_background)
        self.assertIsNotNone(kill_unavailable_reason(task))
        self.assertEqual(
            self.repo.status_counts(window="last_day", now=200000)["running"], 1
        )
        self.assertFalse(self.db.exists())

    def test_union_pagination_counts_and_same_process_dedup(self):
        _create_database(
            self.db,
            [
                (
                    "linked",
                    "x.py",
                    "x",
                    1,
                    "running",
                    "script",
                    12,
                    2,
                    None,
                    None,
                    None,
                    None,
                ),
                (
                    "child",
                    "y.py",
                    "y",
                    3,
                    "running",
                    "script",
                    13,
                    3,
                    None,
                    None,
                    None,
                    None,
                ),
            ],
        )
        self.add("parent", pid=12)
        self.add("unwrapped", pid=14)
        with sqlite3.connect(self.runs) as db:
            db.execute("INSERT INTO task_links VALUES (?,?)", ("linked", "parent"))
            db.execute("INSERT INTO task_links VALUES (?,?)", ("child", "unwrapped"))
        first = self.repo.list_tasks(window="history", limit=1)
        second = self.repo.list_tasks(
            window="history", limit=1, cursor=first.next_cursor
        )
        ids = [page.tasks[0].task_id for page in (first, second)]
        self.assertEqual(set(ids), {"managed:scheduler:parent", "managed:scheduler:unwrapped"})
        self.assertIsNone(second.next_cursor)
        self.assertEqual(first.total, 2)
        self.assertEqual(self.repo.status_counts(window="history")["running"], 2)
        for page in (first, second):
            parent, script = page.tasks[0].parts
            self.assertEqual(parent['task_id'], page.tasks[0].task_id)
            self.assertIsNotNone(self.repo.get_task(script['task_id']))

    def test_completed_daily_groups_preserve_script_outcomes(self):
        from src.api.task_monitor.core import TaskFilters
        legacy = ('task daily_update_20261129 is forfeit, most likely due to '
                  'finished autoupdate, skip daily update')
        _create_database(self.db, [
            (key, '0_daily_update.py', '', 2, status, 'bash', None, 3, 4, code, None, reason)
            for key, status, code, reason in [('old', 'error', 1, legacy), ('new', 'skipped', 0, None),
                ('failed', 'error', 1, legacy + '\nDisk full')]])
        with sqlite3.connect(self.runs) as db:
            for key in ('old', 'new', 'failed'):
                doc = dict(id=key, task='daily_update', phase='complete', started_at=2, finished_at=5)
                db.execute('INSERT INTO runs VALUES (?,?)', (key, json.dumps(doc)))
                db.execute('INSERT INTO task_links VALUES (?,?)', (key, key))
        page = self.repo.list_tasks(window='history', statuses={'skipped'}, filters=TaskFilters(script='0_daily'))
        self.assertEqual(page.total, 2)
        self.assertEqual([part['status'] for part in page.tasks[0].parts], ['complete', 'skipped'])
        counts = self.repo.status_counts(window='history')
        self.assertEqual((counts['skipped'], counts['error'], counts['complete']), (2, 1, 0))
        failed = self.repo.get_task('failed')
        assert failed is not None
        self.assertEqual(failed.status, 'error')

    def test_autofix_history_and_corrupt_row_are_readonly(self):
        af = self.root / "ledger.sqlite"
        with sqlite3.connect(af) as db:
            db.execute("CREATE TABLE fixes(data TEXT)")
            db.execute(
                "INSERT INTO fixes VALUES (?)",
                (
                    json.dumps(
                        {
                            "id": "fix",
                            "phase": "failed",
                            "started_at": 10,
                            "finished_at": 20,
                            "item": {"script": "repair.py"},
                            "error": "bad",
                        }
                    ),
                ),
            )
            db.execute("INSERT INTO fixes VALUES (?)", ("broken",))
        before = af.read_bytes()
        repo = TaskMonitorRepository(self.db, self.root, af)
        page = repo.list_tasks(statuses={"error"}, window="history")
        self.assertEqual(page.total, 1)
        task = repo.get_task(page.tasks[0].task_id)
        assert task is not None
        self.assertEqual(task.exit_error, "bad")
        self.assertEqual(repo.status_counts(window="history")["error"], 1)
        self.assertEqual(before, af.read_bytes())
        self.assertEqual(repo.list_tasks(statuses=set(), window="history").total, 0)


if __name__ == "__main__":
    unittest.main()
