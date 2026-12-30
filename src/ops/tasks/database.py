"""SQLite storage and transactional state changes for tasks."""
from __future__ import annotations
import json
import time
import sqlite3
import psutil
from contextlib import closing
from typing import Any
from datetime import datetime
from pathlib import Path

from src.proj import PATH , Logger , Base , Const
from src.proj.util.filesys.sqlite import DBConnHandler
from src.shared import process

from .contracts import ACTIVE_STATUSES, FAILURE_STATUSES, FINISHED_STATUSES, RunStatus

from .identity import timestamp
from .launch import Launch, capture_launch
from .item import TaskItem

__all__ = ['TaskDatabase', 'TaskSubmissionConflict']

class TaskSubmissionConflict(ValueError):
    """The submission duplicates an existing execution or cannot safely use its ID."""


class TaskDatabase:
    """SQLite-backed persistence layer for task and queue records.

    Tables managed
    --------------
    task_records
        One row per task with status, timing, PID, and exit metadata.
    task_exit_files
        Zero-or-more output file paths per task.
    task_backend_updated
        Tracks tasks that have been updated by the backend process and need a
        frontend refresh.
    queue_records
        Registry of named queues; the most-recently created is the active queue.
    task_queues
        Many-to-many mapping of queues to task IDs.
    """
    def __init__(self , db_name: Base.strPath | None = None) -> None:
        """Initialise the database connection and create tables if they don't exist.

        Parameters
        ----------
        db_name:
            Override the default database file stem. Useful for tests or
            isolated sessions.
        """
        self.db_path = self.get_db_path()
        if db_name is not None:
            self.db_path = self.db_path.with_name(f'{db_name}.db')
        self.db_name = self.db_path.stem
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn_handler = DBConnHandler(self.db_path)
        self.initialize_database()

    @staticmethod
    def get_db_path() -> Path:
        """Return the default path to the SQLite database file."""
        return PATH.app_db / 'interactive_tasks.db'

    def initialize_database(self) -> None:
        """Initialize database and tables, creating them if they do not already exist."""
        # create 5 main tables :
        # task_records : task records
        # task_exit_files : task exit files
        # task_backend_updated : task backend updated records
        # queue_records : queue records , last one is the active queue
        # task_queues : task queues and their task_ids

        with self.conn_handler(check_same_thread = True) as (conn, cursor):
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_records (
                    task_id TEXT PRIMARY KEY,
                    script TEXT NOT NULL,
                    cmd TEXT NOT NULL,
                    create_time REAL NOT NULL,
                    status TEXT NOT NULL,
                    source TEXT,
                    pid INTEGER,
                    start_time REAL,
                    end_time REAL,
                    exit_code INTEGER,
                    exit_message TEXT,
                    exit_error TEXT
                )
                """)
            # Keep task_records unchanged for older TaskItem(**row) readers.
            cursor.execute("""CREATE TABLE IF NOT EXISTS task_launch (
                task_id TEXT PRIMARY KEY, start_time REAL NOT NULL, data TEXT NOT NULL
            )""")
            cursor.execute("""CREATE TRIGGER IF NOT EXISTS remove_task_launch AFTER DELETE ON task_records
                BEGIN DELETE FROM task_launch WHERE task_id=OLD.task_id; END""")
            cursor.execute('CREATE INDEX IF NOT EXISTS ix_task_records_script ON task_records(script)')
            cursor.execute('CREATE INDEX IF NOT EXISTS ix_task_records_status ON task_records(status)')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS ix_task_records_status_effective_start
                ON task_records(status, COALESCE(start_time, create_time) DESC, task_id DESC)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS ix_task_records_effective_start
                ON task_records(COALESCE(start_time, create_time) DESC, task_id DESC)
            ''')

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_exit_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES task_records(task_id)
                )
                """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_backend_updated (
                    task_id TEXT NOT NULL,
                    updated_time REAL NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES task_records(task_id)
                )
                """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS queue_records (
                    queue_id TEXT NOT NULL PRIMARY KEY,
                    create_time REAL NOT NULL
                )
                """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_queues (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    queue_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    FOREIGN KEY (queue_id) REFERENCES queue_records(queue_id),
                    FOREIGN KEY (task_id) REFERENCES task_records(task_id)
                )
                """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS task_submission_keys (
                    task_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES task_records(task_id)
                )
                """)

    @property
    def empty(self) -> bool:
        """True if the task_records table contains no rows."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT * FROM task_records')
            return cursor.fetchone() is None

    @classmethod
    def backup_stats(cls , backup_path : Base.strPath):
        """Get task count from backup database"""
        uri = Path(backup_path).resolve().as_uri() + '?mode=ro'
        with closing(DBConnHandler.get_connection(uri)) as conn:
            cursor = conn.execute('SELECT COUNT(*) FROM task_records')
            task_count = cursor.fetchone()[0]
            cursor.execute('SELECT COUNT(*) FROM queue_records')
            queue_count = cursor.fetchone()[0]
            return {
                'task_count': task_count,
                'queue_count': queue_count,
            }

    def task_count(self) -> int:
        """Return the total number of task records in the database."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT COUNT(*) FROM task_records')
            return cursor.fetchone()[0]

    def clear_database(self) -> None:
        """Clear all records from the database, backing up first to prevent data loss."""
        self.reconcile_stopped_tasks()
        with self.conn_handler as (conn, cursor):
            cursor.execute('BEGIN IMMEDIATE')
            cursor.execute("SELECT 1 FROM task_records WHERE status IN (?, ?) LIMIT 1", ACTIVE_STATUSES)
            if cursor.fetchone() is not None:
                raise ValueError("Active tasks remain. Stop them and wait for exit before clearing history.")
            self.conn_handler.backup()
            cursor.execute('DELETE FROM task_records')
            cursor.execute('DELETE FROM task_exit_files')
            cursor.execute('DELETE FROM queue_records')
            cursor.execute('DELETE FROM task_queues')
            cursor.execute('DELETE FROM task_backend_updated')
            cursor.execute('DELETE FROM task_submission_keys')
            cursor.execute('DELETE FROM sqlite_sequence')
        self.initialize_database()

    def new_task(
        self, task: TaskItem, overwrite: bool = False, *,
        queue_id: str | None = None, fingerprint: str | None = None,
    ) -> None:
        """Reserve the ID and insert the execution and queue link in one write transaction."""
        if task.status not in ACTIVE_STATUSES + FINISHED_STATUSES:
            raise ValueError(f'Invalid task status: {task.status!r}')
        # Use a connection local to the submission, even if callers share this database object.
        with closing(DBConnHandler.get_connection(self.db_path)) as conn, conn:
            cursor = conn.execute('BEGIN IMMEDIATE')
            task_id = task.id
            if overwrite:
                cursor.execute('SELECT status FROM task_records WHERE task_id = ?', (task_id,))
                existing = cursor.fetchone()
                if existing is not None and existing['status'] in ACTIVE_STATUSES:
                    raise TaskSubmissionConflict(f"Task {task.id} is active and cannot be replaced.")
                cursor.execute('DELETE FROM task_submission_keys WHERE task_id = ?', (task_id,))
                cursor.execute('DELETE FROM task_records WHERE task_id = ?', (task_id,))
            elif task_id == task.base_id and task_id:
                task_id = self._allocate_task_id(cursor, task_id, fingerprint)

            script_cmd = task.script_cmd
            cmd = script_cmd.format_command(task_id=task_id) if script_cmd is not None else task.cmd
            cursor.execute("""
            INSERT INTO task_records (
                task_id, script, cmd, create_time,
                status, source, pid, start_time, end_time,
                exit_code, exit_message, exit_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO NOTHING
            """, (
                task_id,
                task.script,
                cmd,
                task.create_time,
                task.status,
                task.source,
                task.pid,
                task.start_time,
                task.end_time,
                task.exit_code,
                task.exit_message,
                task.exit_error
            ))

            if cursor.rowcount != 1:
                raise TaskSubmissionConflict(f'Task {task_id} already exists.')
            if fingerprint is not None:
                cursor.execute('INSERT INTO task_submission_keys VALUES (?, ?)', (task_id, fingerprint))
            cursor.execute("DELETE FROM task_exit_files WHERE task_id = ?", (task_id,))
            for file_path in task.exit_files or []:
                cursor.execute("""
                INSERT INTO task_exit_files (task_id, file_path)
                VALUES (?, ?)
                """, (task_id, file_path))
            if queue_id is not None:
                cursor.execute('INSERT INTO task_queues (queue_id, task_id) VALUES (?, ?)', (queue_id, task_id))
        task.task_id = task_id
        task.cmd = cmd
        if script_cmd is not None:
            script_cmd.params['task_id'] = task_id

    @staticmethod
    def _allocate_task_id(cursor: sqlite3.Cursor, base_id: str, fingerprint: str | None) -> str:
        # Task IDs form a primary-key range. The ASCII character immediately after @ is A.
        prefix = f'{base_id}@'
        rows = cursor.execute("""
            SELECT t.task_id, k.fingerprint
            FROM task_records AS t LEFT JOIN task_submission_keys AS k USING (task_id)
            WHERE t.task_id = ? OR (t.task_id >= ? AND t.task_id < ?)
        """, (base_id, prefix, f'{base_id}A'))
        highest = 0
        for task_id, saved in rows:
            suffix = task_id.removeprefix(prefix)
            if task_id != base_id and not (suffix.isascii() and suffix.isdecimal()):
                continue
            if fingerprint is None or saved is None:
                raise TaskSubmissionConflict(
                    f'Task {task_id} already exists. Cannot distinguish submissions with unrecorded parameters.'
                )
            if fingerprint == saved:
                raise TaskSubmissionConflict(f'Task {task_id} already exists with the same effective parameters.')
            highest = max(highest, 1 if task_id == base_id else int(suffix))
        return f'{base_id}@{highest + 1}' if highest else base_id

    def new_queue(self, queue_id: str , exist_ok: bool = False) -> None:
        """Register a new queue in queue_records.

        Parameters
        ----------
        queue_id:
            Unique identifier for the queue.
        exist_ok:
            If True, silently skip insertion when the queue already exists.
        """
        with self.conn_handler as (conn, cursor):
            if exist_ok:
                cursor.execute('SELECT * FROM queue_records WHERE queue_id = ?', (queue_id,))
                if cursor.fetchone() is not None:
                    return
            cursor.execute("""
            INSERT INTO queue_records (queue_id, create_time)
                VALUES (?, ?)
                """, (queue_id, timestamp()))

    def update_task(self, task_id: str, backend_updated: bool = False, **kwargs) -> None:
        """Update one or more columns of an existing task record.

        Parameters
        ----------
        task_id:
            The task to update.
        backend_updated:
            If True, upsert ``task_backend_updated`` so the frontend knows to
            refresh this task on the next poll.
        **kwargs:
            Column-value pairs to write; ``exit_files`` is handled separately.
        """
        self._update_task(task_id, backend_updated, **kwargs)

    def _update_task(self, task_id: str, backend_updated: bool, *, observed: TaskItem | None = None,
                     claim: bool = False, **kwargs) -> bool:
        from src.proj.util.script.task_journal import database_busy

        attempt = 1
        while True:
            try:
                return self._update_task_once(task_id, backend_updated, observed=observed, claim=claim, **kwargs)
            except sqlite3.OperationalError as exc:
                if not database_busy(exc) or attempt == 3:
                    raise
                time.sleep(.1 * attempt)
                attempt += 1

    def persist_completion(self, task_id: str, **updates) -> None:
        """Journal before SQLite access so a busy database cannot lose completion."""
        from src.proj.util.script.task_journal import database_busy, journal_path, save_journal, read_journal

        outputs = read_journal(task_id, 'outputs').get('exit_files', [])
        updates['exit_files'] = list(dict.fromkeys(str(p) for p in [*(updates.get('exit_files') or []), *outputs]))
        save_journal(task_id, 'completion', updates)
        try:
            self.update_task(task_id, backend_updated=True, **updates)
        except sqlite3.OperationalError as exc:
            if not database_busy(exc):
                raise
            Logger.warning(f'Task {task_id}: database busy; completion saved for watchdog replay')
        else:
            journal_path(task_id, 'completion').unlink(missing_ok=True)

    def _update_task_once(self, task_id: str, backend_updated: bool = False, *,
                          observed: TaskItem | None = None, claim: bool = False,
                          launch: Launch | None = None, **kwargs) -> bool:
        if not kwargs or not task_id or (observed is not None and observed.status not in ACTIVE_STATUSES):
            return False
        if 'status' in kwargs:
            from src.ops.scheduling.run_store import timeout_override
            kwargs.update(timeout_override(task_id))
            if kwargs['status'] not in ACTIVE_STATUSES + FINISHED_STATUSES:
                raise ValueError(f"Invalid task status: {kwargs['status']!r}")
        with self.conn_handler as (conn, cursor):
            cursor.execute('BEGIN IMMEDIATE')
            existing = cursor.execute('SELECT status FROM task_records WHERE task_id = ?', (task_id,)).fetchone()
            if existing is None:
                return False
            if claim and existing['status'] != 'starting':
                raise TaskSubmissionConflict(f'Task {task_id} was already started or stopped.')
            exit_files = kwargs.pop('exit_files' , None)
            query = ' '.join([
                "UPDATE task_records SET",
                ", ".join([f"{k} = ?" for k in kwargs.keys()]),
                "WHERE task_id = ?"
            ])
            params = list(kwargs.values()) + [task_id]
            if observed is not None:
                # The PID probe happened outside the transaction. Apply its result
                # only to the same active process, including the pre-PID launch case.
                query += " AND status = ? AND pid IS ? AND start_time IS ? AND create_time = ?"
                params.extend((observed.status, observed.pid, observed.start_time, observed.create_time))
            if kwargs:
                cursor.execute(query, params)
                if observed is not None and cursor.rowcount == 0:
                    return False

            if launch is not None:
                cursor.execute("INSERT OR REPLACE INTO task_launch VALUES (?, ?, ?)",
                               (task_id, kwargs['start_time'], json.dumps(launch)))
            if exit_files:
                cursor.execute("DELETE FROM task_exit_files WHERE task_id = ?", (task_id,))
                for file_path in exit_files:
                    cursor.execute("""
                    INSERT INTO task_exit_files (task_id, file_path)
                    VALUES (?, ?)
                    """, (task_id, file_path))
            if backend_updated:
                cursor.execute(
                    """
                    INSERT INTO task_backend_updated (task_id, updated_time)
                    VALUES (?, ?)
                    """,
                    (task_id, timestamp()),
                )

            if 'status' in kwargs:
                cursor.execute('SELECT status FROM task_records WHERE task_id = ?', (task_id,))
                new_status = cursor.fetchone()['status']
        if 'status' in kwargs:
            if kwargs['status'] != new_status:
                raise ValueError(f"Task {task_id} status update failed , expected {kwargs['status']} but got {new_status}")
            else:
                new_kwargs = {'status' : new_status} | {k: v for k, v in kwargs.items() if k != 'status'}
                for k, v in new_kwargs.items():
                    if k.endswith('_time'):
                        assert v is None or isinstance(v, float) , f'{k} must be a float, but got {type(v)}'
                        new_kwargs[k] = f'{v} ({datetime.fromtimestamp(v).strftime('%Y-%m-%d %H:%M:%S')})' if v else 'None'
                Logger.info(f"Task {task_id} status [{new_status.upper()}]")
        return True

    def record_start(self, task_id: str, *, pid: int, start_time: float, claim: bool = False) -> None:
        """Require a persisted execution and optionally claim a pending launch."""
        if not self._update_task(task_id, True, status='running', pid=pid, start_time=start_time, claim=claim,
                                 launch=capture_launch(PATH.main)):
            raise KeyError(f'No persisted task for recorder: {task_id}')

    def record_operator_stop(
        self, task_id: str, observed: TaskItem, *, end_time: float, exit_code: int, exit_error: str, exit_files: list[str],
    ) -> bool:
        """Save a confirmed operator stop only if the same execution is still active."""
        return self._update_task(task_id, True, observed=observed, status='killed', end_time=end_time,
                                 exit_code=exit_code, exit_error=exit_error, exit_files=exit_files)

    def check_task_status(self, task_id: str) -> RunStatus:
        """Check task status"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT status FROM task_records WHERE task_id = ?', (task_id,))
            row = cursor.fetchone()
            if row is None:
                raise KeyError(task_id)
            return row['status']

    def get_killed_tasks_since(self, since: float) -> list[TaskItem]:
        """Return killed tasks finalized on or after ``since``."""
        with self.conn_handler as (conn, cursor):
            cursor.execute(
                "SELECT task_id FROM task_records WHERE status = 'killed' AND end_time >= ? ORDER BY end_time",
                (since,),
            )
            task_ids = [row['task_id'] for row in cursor.fetchall()]
        return [task for task_id in task_ids if (task := self.get_task(task_id)) is not None]

    def reconcile_stopped_tasks(
        self, starting_timeout: float | None = None, *, task_id: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Persist final state for stopped or never-started recorded tasks.

        This is intentionally safe to call repeatedly. A task still recorded as
        active after its PID exits is finalized as ``killed``; a retained crash
        file is attached when available. This database-level reconciliation is
        deliberately quiet. External notification belongs to the independent
        task watchdog. Interactive refresh can reconcile one task by ID.
        """
        if starting_timeout is None:
            configured_timeout = Const.Pref.interactive.get('task_starting_timeout', 20)
            starting_timeout = float(configured_timeout) if isinstance(configured_timeout, (int, float)) else 20.0
        task_ids: list[str]
        if task_id is None:
            with self.conn_handler as (conn, cursor):
                cursor.execute("SELECT task_id FROM task_records WHERE status IN (?, ?)", ACTIVE_STATUSES)
                task_ids = [row['task_id'] for row in cursor.fetchall()]
        else:
            task_ids = [task_id]
        changed: dict[str, dict[str, Any]] = {}
        for task_id in task_ids:
            task = self.get_task(task_id)
            if task is None or not task.is_running:
                continue
            from src.proj.util.script.task_journal import read_journal, journal_path, database_busy

            pending = read_journal(task_id, 'completion')
            if pending:
                try:
                    self.update_task(task_id, backend_updated=True, **pending)
                except sqlite3.OperationalError as exc:
                    if not database_busy(exc):
                        raise
                    continue  # Durable completion exists: never infer a kill from the PID.
                journal_path(task_id, 'completion').unlink(missing_ok=True)
                current = self.get_task(task_id)
                changed[task_id] = dict(pending, status=current.status if current else pending['status'])
                continue
            crash_protector_paths = task.get_crash_protector()
            saved_outputs = read_journal(task_id, 'outputs').get('exit_files', [])
            recovered_outputs = list(dict.fromkeys(str(p) for p in [
                *crash_protector_paths, *(task.exit_files or []), *saved_outputs]))
            recovered_outputs = [str(p) for p in recovered_outputs if Path(p).is_file()]
            if task.is_running and task.pid is None:
                if timestamp() - task.create_time < starting_timeout:
                    continue
                updates = {
                    'status': 'error',
                    'end_time': timestamp(),
                    'exit_code': 1,
                    'exit_error': (
                        f'Task did not receive a process PID within {starting_timeout:g} seconds. '
                        'The launch likely failed before BackendTaskRecorder entered.'
                    ),
                }
                if crash_protector_paths:
                    updates['exit_files'] = crash_protector_paths
            elif task.pid is not None and self._recorded_process_stopped(task):
                updates = {
                    'status': 'killed',
                    'end_time': timestamp(),
                    'exit_code': 1,
                    'exit_error': (
                        f'Process {task.pid} ended unexpectedly before its recorder could persist completion. '
                        + ('See the recovered crash-protector output.' if crash_protector_paths else
                           'See the registered task output files.' if recovered_outputs else
                           'No persisted task output was recovered.')
                    ),
                }
                if crash_protector_paths:
                    updates['exit_files'] = crash_protector_paths
            else:
                continue
            if recovered_outputs:
                updates['exit_files'] = recovered_outputs
            # A recorder can leave a journal and exit while the PID probe is in
            # flight. Keep its row active so the next pass can replay completion.
            if not read_journal(task_id, 'completion') and self._update_task(
                task_id, backend_updated=True, observed=task, **updates
            ):
                changed[task_id] = updates
        return changed

    @staticmethod
    def _recorded_process_stopped(task: TaskItem) -> bool:
        """Return whether the recorded process ended or its PID was reused."""
        assert task.pid is not None
        try:
            status = process.check_status(task.pid)
        except psutil.NoSuchProcess:
            return True
        except (psutil.AccessDenied, OSError):
            return False  # An unavailable probe is not evidence of termination.
        if status in ('complete', 'zombie'):
            return True
        if task.start_time is None:
            return False
        try:
            process_start = psutil.Process(task.pid).create_time()
        except psutil.NoSuchProcess:
            return True
        except (psutil.AccessDenied, OSError):
            return False
        # An interactive task starts inside an already-running CLI process.
        # Only a process born AFTER this task started indicates PID reuse.
        return process_start > task.start_time

    def recovered_crash_logs_due(self, retention_hours: float = 24) -> list[tuple[str, Path]]:
        """Return ended crash-protector attachments whose raw retention elapsed."""
        cutoff = timestamp() - retention_hours * 3600
        crash_dir = PATH.runtime.joinpath('crash_protector').resolve()
        with self.conn_handler as (conn, cursor):
            cursor.execute(
                """
                SELECT t.task_id, f.file_path
                FROM task_exit_files AS f
                JOIN task_records AS t ON t.task_id = f.task_id
                WHERE t.status IN ('error', 'killed') AND t.end_time <= ?
                """,
                (cutoff,),
            )
            candidates = cursor.fetchall()
        due: list[tuple[str, Path]] = []
        for candidate in candidates:
            path = Path(candidate['file_path'])
            try:
                if path.resolve().is_relative_to(crash_dir):
                    due.append((candidate['task_id'], path))
            except OSError:
                continue
        return due

    def prune_recovered_crash_logs(
        self, retention_hours: float = 24, *, cached_paths: set[Path] | None = None,
    ) -> list[Path]:
        """Remove recovered crash logs after their monitor retention window.

        Only crash-protector files attached to already-ended ``error`` or
        ``killed`` tasks are eligible.  Active logs and normal task output are
        never touched.
        """
        removed: list[Path] = []
        allowed = {path.resolve() for path in cached_paths} if cached_paths is not None else None
        for _, path in self.recovered_crash_logs_due(retention_hours):
            try:
                resolved = path.resolve()
                if allowed is not None and resolved not in allowed:
                    continue
                resolved.unlink(missing_ok=True)
            except OSError:
                continue
            removed.append(path)
        return removed

    def get_backend_updated_tasks(self) -> list[str]:
        """Get backend updated tasks"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT task_id FROM task_backend_updated')
            return [row['task_id'] for row in cursor.fetchall()]

    def clear_backend_updated_tasks(self, task_ids: list[str] | None = None) -> None:
        """Remove all entries from the task_backend_updated tracking table."""
        if not task_ids:
            return
        ph = ','.join('?' * len(task_ids))
        with self.conn_handler as (conn, cursor):
            cursor.execute(f'DELETE FROM task_backend_updated WHERE task_id IN ({ph})', tuple(task_ids),)

    def is_backend_updated(self, task_id: str) -> bool:
        """Check if task is backend updated"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT * FROM task_backend_updated WHERE task_id = ?', (task_id,))
            return cursor.fetchone() is not None

    def del_backend_updated_task(self, task_id: str) -> None:
        """Remove the backend-updated marker for a single task."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('DELETE FROM task_backend_updated WHERE task_id = ?', (task_id,))

    def sync_queue(self, queue_id: str) -> None:
        """Rebuild the task_queues entries for *queue_id* from all task_records."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT task_id FROM task_records')
            task_ids = [row['task_id'] for row in cursor.fetchall()]
            cursor.execute('DELETE FROM task_queues WHERE queue_id = ?', (queue_id,))
            for task_id in task_ids:
                cursor.execute('INSERT INTO task_queues (queue_id, task_id) VALUES (?, ?)', (queue_id, task_id))

    def clear_queue(self, queue_id: str) -> None:
        """Remove all task associations for the given queue (task records are kept)."""
        with self.conn_handler as (conn, cursor):
            cursor.execute("DELETE FROM task_queues WHERE queue_id = ?", (queue_id,))

    def get_task(self, task_id: str) -> TaskItem | None:
        """Get task information"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT * FROM task_records WHERE task_id = ?', (task_id,))
            task = cursor.fetchone()
            if not task:
                return None

            cursor.execute('SELECT file_path FROM task_exit_files WHERE task_id = ?', (task_id,))
            files = [row['file_path'] for row in cursor.fetchall()]

            task : dict[str, Any] = dict(task) | {'exit_files': files}
            item = TaskItem(**task)
        return item

    def get_tasks(self, task_ids: list[str]) -> list[TaskItem]:
        """Get tasks information"""
        tasks = []
        with self.conn_handler as (conn, cursor):
            placeholders = ','.join(['?'] * len(task_ids))
            query = f'SELECT * FROM task_records WHERE task_id IN ({placeholders})'
            cursor.execute(query, task_ids)
            tasks = {row['task_id']: TaskItem(**dict(row)) for row in cursor.fetchall()}

            query = f'SELECT * FROM task_exit_files WHERE task_id IN ({placeholders})'
            cursor.execute(query, task_ids)
            exit_files : dict[str, list[str]] = {}
            for row in cursor.fetchall():
                if row['task_id'] not in exit_files:
                    exit_files[row['task_id']] = []
                exit_files[row['task_id']].append(row['file_path'])
            for task_id, files in exit_files.items():
                tasks[task_id].exit_files = files or None

        return list(tasks.values())

    def add_queue_task(self, queue_id: str, task_id: str, *, move_to_end: bool = False) -> None:
        """Associate a task with a queue, optionally repositioning the link atomically."""
        with self.conn_handler as (conn, cursor):
            if move_to_end:
                cursor.execute('DELETE FROM task_queues WHERE queue_id = ? AND task_id = ?', (queue_id, task_id))
            cursor.execute('INSERT INTO task_queues (queue_id, task_id) VALUES (?, ?)', (queue_id, task_id))

    def del_queue_task(self, queue_id: str , task_id: str) -> None:
        """Remove a task association from a queue."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('DELETE FROM task_queues WHERE queue_id = ? AND task_id = ?', (queue_id, task_id))

    def get_queue_tasks(self, queue_id: str , max_queue_size: int | None = None) -> list[TaskItem]:
        """Get queue information"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT task_id FROM task_queues WHERE queue_id = ?', (queue_id,))
            task_ids = [row['task_id'] for row in cursor.fetchall()]
            if max_queue_size:
                task_ids = task_ids[-max_queue_size:]
            return self.get_tasks(task_ids)

    def active_queue(self) -> str:
        """get the last queue in table queue_records"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT queue_id FROM queue_records ORDER BY create_time DESC LIMIT 1')
            queue = cursor.fetchone()
            if queue:
                return queue['queue_id']
            else:
                return 'default'

    def del_task(self, task_id: str, check: bool = True, force: bool = False) -> None:
        """Delete a historical record and its queue links in one transaction."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('BEGIN IMMEDIATE')
            cursor.execute('SELECT status FROM task_records WHERE task_id = ?', (task_id,))
            task = cursor.fetchone()
            if task is None:
                return
            if task['status'] in ACTIVE_STATUSES:
                raise ValueError(f"Task {task_id} is still active. Stop it and wait for exit before deleting history.")
            if check and not force and task['status'] not in FAILURE_STATUSES:
                raise ValueError(f"Task {task_id} is not an error task and cannot be deleted by cleanup.")
            cursor.execute('DELETE FROM task_queues WHERE task_id = ?', (task_id,))
            cursor.execute('DELETE FROM task_backend_updated WHERE task_id = ?', (task_id,))
            cursor.execute('DELETE FROM task_exit_files WHERE task_id = ?', (task_id,))
            cursor.execute('DELETE FROM task_submission_keys WHERE task_id = ?', (task_id,))
            cursor.execute('DELETE FROM task_records WHERE task_id = ?', (task_id,))
        Logger.success(f"Task {task_id} successfully deleted")

    def del_queue(self, queue_id: str):
        """Delete queue and related tasks"""
        assert False , 'not implemented'
        with self.conn_handler as (conn, cursor):
            cursor.execute("DELETE FROM task_queues WHERE queue_id = ?", (queue_id,))
            cursor.execute("DELETE FROM queue_records WHERE queue_id = ?", (queue_id,))
            if cursor.rowcount == 0:
                Logger.alert1(f"Queue ID {queue_id} not found, nothing to delete")
            else:
                Logger.success(f"Queue ID {queue_id} successfully deleted")

    def get_backup_paths(self) -> list[Path]:
        """Return a list of all backup database file paths."""
        return self.conn_handler.all_backup_paths()

    def restore_backup(self, backup_path: Base.strPath) -> None:
        """Restore task history atomically after verifying both databases are idle."""
        self.conn_handler.restore(
            backup_path, optional_tables=('task_submission_keys',), prepare=self._check_restore_status,
        )

    @staticmethod
    def _check_restore_status(conn: sqlite3.Connection) -> None:
        sql = 'SELECT 1 FROM {}.task_records WHERE status IN (?, ?) LIMIT 1'
        if conn.execute(sql.format('main'), ACTIVE_STATUSES).fetchone() is not None:
            raise ValueError('Active tasks remain. Stop them and wait for exit before restoring history.')
        if conn.execute(sql.format('snapshot'), ACTIVE_STATUSES).fetchone() is not None:
            raise ValueError('Backup contains active tasks. Select a backup taken after tasks stopped.')
