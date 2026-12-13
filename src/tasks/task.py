"""
Task lifecycle, queue state, and SQLite persistence for script execution.

Classes
-------
TaskDatabase
    SQLite-backed persistence layer for all task, queue, and exit-file records.
TaskQueue
    In-memory ordered collection of :class:`TaskItem` objects backed by
    :class:`TaskDatabase`, with filtering, pagination, and refresh logic.
TaskItem
    Dataclass representing a single pipeline script execution, including its
    process PID, status transitions, timing, and output metadata.

Module-level helpers
--------------------
timestamp()
    Current POSIX timestamp as a float.
runs_page_url(script_key)
    Derive the Streamlit page URL for a given script key.
"""

from __future__ import annotations
import os , sys , re , time
import sqlite3
import pandas as pd
import psutil
from typing import Any , Literal , TypeAlias
from collections.abc import Sequence
from dataclasses import dataclass , field , asdict
from datetime import datetime
from pathlib import Path

from src.proj import PATH , Logger , Base , Const
from src.proj.util.functional.parallel import is_main_process
from src.proj.util.script import ScriptCmd
from src.proj.util.filesys.sqlite import DBConnHandler
from src.proj.util.shell import process

from .contracts import ACTIVE_STATUSES, FAILURE_STATUSES, FINISHED_STATUSES, RunStatus

__all__ = [
    'TaskDatabase' , 'TaskQueue' , 'TaskItem' , 'TaskSubmissionConflict' , 'runs_page_url'
]

RunSource : TypeAlias = Literal['script' , 'shell' , 'os'] | str
TimeType : TypeAlias = Literal['create', 'start', 'end']
InfoType : TypeAlias = Literal['all' , 'enter' , 'exit']

def timestamp() -> float:
    """Return the current UTC time as a POSIX timestamp (seconds since epoch)."""
    return datetime.now().timestamp()

def runs_page_url(script_key : str):
    """get runs page url"""
    return "pages/_" + re.sub(r'[/\\]', '_', script_key)
    
class TaskSubmissionConflict(ValueError):
    """A task already owns this script and second's execution ID."""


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
            
    @property
    def empty(self) -> bool:
        """True if the task_records table contains no rows."""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT * FROM task_records')
            return cursor.fetchone() is None
        
    @classmethod
    def backup_stats(cls , backup_path : Base.strPath):
        """Get task count from backup database"""
        with DBConnHandler(backup_path) as (conn, cursor):
            cursor.execute('SELECT COUNT(*) FROM task_records')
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
            cursor.execute('DELETE FROM sqlite_sequence')
        self.initialize_database()
    
    def new_task(self, task: TaskItem, overwrite: bool = False, *, queue_id: str | None = None) -> None:
        """Insert the execution, exit-file rows and optional queue link together."""
        if task.status not in ACTIVE_STATUSES + FINISHED_STATUSES:
            raise ValueError(f'Invalid task status: {task.status!r}')
        with self.conn_handler as (conn, cursor):
            if overwrite:
                cursor.execute('BEGIN IMMEDIATE')
                cursor.execute('SELECT status FROM task_records WHERE task_id = ?', (task.id,))
                existing = cursor.fetchone()
                if existing is not None and existing['status'] in ACTIVE_STATUSES:
                    raise TaskSubmissionConflict(f"Task {task.id} is active and cannot be replaced.")
                cursor.execute('DELETE FROM task_records WHERE task_id = ?', (task.id,))
                
            cursor.execute("""
            INSERT INTO task_records (
                task_id, script, cmd, create_time, 
                status, source, pid, start_time, end_time, 
                exit_code, exit_message, exit_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO NOTHING
            """, (
                task.id,
                task.script,
                task.cmd,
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
                raise TaskSubmissionConflict(f"Task {task.id} already exists. Submit again after this second.")
            cursor.execute("DELETE FROM task_exit_files WHERE task_id = ?", (task.id,))
            for file_path in task.exit_files or []:
                cursor.execute("""
                INSERT INTO task_exit_files (task_id, file_path)
                VALUES (?, ?)
                """, (task.id, file_path))
            if queue_id is not None:
                cursor.execute('INSERT INTO task_queues (queue_id, task_id) VALUES (?, ?)', (queue_id, task.id))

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
                     **kwargs) -> bool:
        from src.proj.util.script.task_journal import database_busy

        attempt = 1
        while True:
            try:
                return self._update_task_once(task_id, backend_updated, observed=observed, **kwargs)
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
                          observed: TaskItem | None = None, **kwargs) -> bool:
        if not kwargs or not task_id or (observed is not None and observed.status not in ACTIVE_STATUSES):
            return False
        if 'status' in kwargs:
            from src.automation.scheduling.runtime import timeout_override
            kwargs.update(timeout_override(task_id))
            if kwargs['status'] not in ACTIVE_STATUSES + FINISHED_STATUSES:
                raise ValueError(f"Invalid task status: {kwargs['status']!r}")
        with self.conn_handler as (conn, cursor):
            cursor.execute('BEGIN IMMEDIATE')
            cursor.execute('SELECT 1 FROM task_records WHERE task_id = ?', (task_id,))
            if cursor.fetchone() is None:
                return False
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

    def record_start(self, task_id: str, *, pid: int, start_time: float) -> None:
        """Require a persisted execution before entering a script recorder."""
        if not self._update_task(task_id, True, status='running', pid=pid, start_time=start_time):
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

    def restore_backup(self , backup_path : Base.strPath) -> None:
        """Clear the live database and restore from a backup file.

        Parameters
        ----------
        backup_path:
            Path to the SQLite backup file to restore from.
        """
        self.clear_database()
        self.conn_handler.restore(backup_path , delete_backup = True)

class TaskQueue:
    """Ordered, in-memory collection of :class:`TaskItem` objects backed by :class:`TaskDatabase`.

    Maintains at most *max_queue_size* items (oldest evicted first).  Supports
    filtered views, batch refresh from the database, and task status counts.

    Parameters
    ----------
    queue_id:
        Name of the queue to load; defaults to the most recently created queue.
    max_queue_size:
        Maximum number of items to keep in memory (None = unlimited).
    task_db:
        Shared database instance; a new one is created if not supplied.
    """
    _instance : TaskQueue | None = None

    def __new__(cls , *args , **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self , queue_id : str | None = None , max_queue_size : int | None = 100 , task_db : TaskDatabase | None = None) -> None:
        assert max_queue_size is None or max_queue_size > 0 , 'max_queue_size must be None or greater than 0'
        self.task_db = task_db or TaskDatabase()
        self.queue_id = queue_id or self.task_db.active_queue()
        self.task_db.new_queue(self.queue_id , exist_ok = True)
        self.max_queue_size = max_queue_size
        self.reload()
    
    def __iter__(self):
        """Iterate over task IDs in queue insertion order."""
        return iter(self.queue.keys())

    def __len__(self) -> int:
        """Return the number of tasks currently held in the queue."""
        return len(self.queue)

    def __repr__(self) -> str:
        """Return a debug string showing queue_id, size limit, and current length."""
        return f"TaskQueue(queue_id={self.queue_id},max_queue_size={self.max_queue_size},length={len(self)})"

    def __contains__(self, item : TaskItem) -> bool:
        """Return True if *item* is present in the queue."""
        return item in self.queue.values()

    def get(self, task_id : str | None = None) -> TaskItem | None:
        """Return the :class:`TaskItem` with the given *task_id*, or None."""
        if task_id is None:
            return None
        return self.queue.get(task_id)

    def keys(self):
        """Return task-ID keys from the underlying queue dict."""
        return self.queue.keys()

    def values(self):
        """Return :class:`TaskItem` values from the underlying queue dict."""
        return self.queue.values()

    def items(self):
        """Return ``(task_id, TaskItem)`` pairs from the underlying queue dict."""
        return self.queue.items()

    @property
    def empty(self) -> bool:
        """True if the queue contains no task items."""
        return Base.empty(self.queue)

    def reload(self) -> None:
        """Re-fetch all queue tasks from the database and do an initial refresh."""
        self.queue = {task.id: task.set_task_db(self.task_db) for task in self.task_db.get_queue_tasks(self.queue_id, self.max_queue_size)}
        self.refresh()

    def queue_content(self) -> dict[str, dict]:
        """Return a snapshot dict of ``{task_id: task_dict}`` after refreshing."""
        self.refresh()
        return {task.id: task.to_dict() for task in self.queue.values()}

    def add(self, item : TaskItem) -> None:
        """Append *item* to the queue, evicting the oldest entry if over the size limit.

        Also persists the association in the database.
        """
        assert item.id not in self.queue , f'TaskItem {item.id} already exists'
        self.task_db.add_queue_task(self.queue_id, item.id, move_to_end=True)
        self._remember(item)

    def _remember(self, item: TaskItem) -> None:
        self.queue[item.id] = item
        if self.max_queue_size and len(self.queue) > self.max_queue_size:
            self.queue.pop(list(self.queue.keys())[0])

    def create_item(self , script : Base.strPath | None = None , source : str | None = None) -> TaskItem:
        """Create a new :class:`TaskItem`, persist it, and add it to this queue."""
        return TaskItem.create(script, source=source, queue=self)

    def delist(self, item : TaskItem) -> None:
        """Remove *item* from the in-memory queue and its database queue association.

        The underlying task record is NOT deleted.
        """
        self.task_db.del_queue_task(self.queue_id, item.id)
        self.queue.pop(item.id, None)

    def remove(self, item : TaskItem , force : bool = False) -> None:
        """Remove *item* from the queue and permanently delete its task record.

        Parameters
        ----------
        force:
            If True, delete even tasks not in an error/killed state.
        """
        self.task_db.del_task(item.id, check=True, force=force)
        self.queue.pop(item.id, None)

    def clear_queue_only(self) -> None:
        """Remove all items from the in-memory queue and its database associations without deleting task records."""
        self.task_db.clear_queue(self.queue_id)
        self.queue.clear()

    def clear(self) -> None:
        """Clear task history after confirming all executions have ended."""
        self.task_db.clear_database()
        self.queue.clear()

    def count(self, status : RunStatus) -> int:
        """Return the number of tasks with the given *status*."""
        return [item.status for item in self.queue.values()].count(status)

    def refresh(self , backend_only : bool = False) -> dict[str, dict[str, Any]]:
        """Pull updates for running and backend-updated tasks from the database.

        Returns True (or a non-empty list) if any task changed status, False (or
        an empty list) otherwise.
        """
        item_ids = self.task_db.get_backend_updated_tasks()
        if not backend_only:
            item_ids += [item.id for item in self.queue.values() if item.is_running]
        if not item_ids:
            return {}
        item_ids = list(set(item_ids))
        changed = {item_id: self.queue[item_id].refresh() for item_id in item_ids if item_id in self.queue}
        if orphan_ids := [item_id for item_id in item_ids if item_id not in self.queue]:
            self.task_db.clear_backend_updated_tasks(orphan_ids)
        return {k : v for k, v in changed.items() if v}
    
    def sync(self) -> None:
        """sync tasks in record into current queue"""
        self.task_db.sync_queue(self.queue_id)
        self.reload()
            
    def status_message(self , queue : dict[str, TaskItem] | None = None) -> str:
        """Return a pipe-separated summary string of task status counts.

        Example: ``"Total: 5 | Running: 1 | Complete: 3 | Error: 1"``
        """
        if queue is None:
            queue = self.queue
        status = [item.status for item in queue.values()]
        counts = {
            'total': len(status),
            'running': status.count('running'),
            'complete': status.count('complete'),
            'error': status.count('error')
        }
        msg = ' | '.join([f"{k.title()}: {v}" for k, v in counts.items()])
        return msg

    def source_message(self , queue : dict[str, TaskItem] | None = None) -> str:
        """Return a pipe-separated summary string of task source counts (py/app/bash/other)."""
        if queue is None:
            queue = self.queue
        source = [item.source for item in queue.values()]
        counts = {
            'total': len(source),
            'py': source.count('py'),
            'app': source.count('app'),
            'bash': source.count('bash')
        }
        counts['other'] = 2 * len(source) - sum(counts.values())
        msg = ' | '.join([f"{k.title()}: {v}" for k, v in counts.items()])
        return msg

    def filter(self, status : str | None = None,
               source : str | None = None,
               folder : list[Path] | None = None,
               file : list[Path] | None = None ,
               queue : dict[str, TaskItem] | None = None) -> dict[str, TaskItem]:
        """Return a filtered, sorted copy of the queue.

        Parameters
        ----------
        status:
            Filter by status string (e.g. ``'running'``); ``'all'`` or None skips.
        source:
            Filter by source (``'py'``, ``'app'``, ``'bash'``, ``'other'``).
        folder:
            Keep only tasks whose script resides inside one of these folders.
        file:
            Keep only tasks whose script path is in this exact list.
        queue:
            Alternative queue dict to filter; defaults to ``self.queue``.
        """
        if queue is None: 
            queue = self.queue.copy()
        else:
            queue = {k: v for k, v in queue.items()}
        if status and status.lower() != 'all':
            queue = {k: v for k, v in queue.items() if v.status == status.lower()}
        if source:
            if source.lower() == 'all':
                ...
            elif source.lower() == 'other':
                queue = {k: v for k, v in queue.items() if v.source not in ['py', 'bash', 'app']}
            else:
                queue = {k: v for k, v in queue.items() if v.source == source.lower()}
        if folder:
            queue = {k: v for k, v in queue.items() if any(v.path.is_relative_to(f) for f in folder)}
        if file:
            queue = {k: v for k, v in queue.items() if v.path in file}
        return {item.id: item for item in self.sort(queue)}   
    
    def latest_n(self , num : int = 10 , script_key : str | None = None) -> dict[str, TaskItem]:
        """Return the *num* most-recently created tasks, optionally filtered by *script_key*."""
        if script_key is None:
            d = self.queue.copy()
        else:
            d = {k:v for k,v in self.queue.items() if v.script_key == script_key}
        return {item.id: item for item in self.sort(d)[:num]}
    
    def latest(self , script_key : str | None = None) -> TaskItem | None:
        """Return the single most-recently created task, or None if the queue is empty."""
        d = self.latest_n(1 , script_key)
        if d:
            return list(d.values())[0]
        else:
            return None
    
    @classmethod
    def sort(
        cls , task_items : dict[str, TaskItem] | list[TaskItem] | Sequence[TaskItem], 
        key : str = 'create_time' , reverse : bool = True
    ) -> list[TaskItem]:
        """Sort *task_items* by the given attribute *key*, newest first by default."""
        if isinstance(task_items, dict):
            task_items = list(task_items.values())
        return sorted(task_items, key=lambda x: getattr(x, key), reverse=reverse)
    
@dataclass
class TaskItem:
    """Dataclass representing a single pipeline script execution.

    Attributes
    ----------
    script:
        Absolute path to the script file as a string (no spaces, no ``@``).
    cmd:
        The full command string used to launch the script.
    create_time:
        POSIX timestamp when the task was created.
    status:
        Current lifecycle state: ``'starting'``, ``'running'``, ``'complete'``,
        ``'error'``, or ``'killed'``.
    source:
        How the task was launched: ``'py'`` (direct Python), ``'app'``
        (Streamlit UI), or ``'bash'`` (shell).
    pid:
        OS process ID once the subprocess has started.
    start_time, end_time:
        POSIX timestamps for process start and end.
    exit_code:
        Numeric exit code returned by :class:`BackendTaskRecorder`.
    exit_message:
        Human-readable summary from :class:`BackendTaskRecorder`.
    exit_files:
        List of output file paths returned by the script.
    exit_error:
        Traceback or error description on failure.
    task_id:
        Auto-computed on ``__post_init__``; equals ``id``.
    """
    script : str
    cmd : str = ''
    create_time : float = field(default_factory=timestamp)
    status : RunStatus = 'starting'
    source : RunSource | Any = None
    pid : int | None = None
    start_time : float | None = None
    end_time : float | None = None
    exit_code : int | None = None
    exit_message : str | None = None
    exit_files : list[str] | None = None
    exit_error : str | None = None

    task_id : str | None = None
    
    def __post_init__(self) -> None:
        """Validate fields, normalise ``source``, and initialise transient attributes."""
        assert isinstance(self.script, str) , f'script must be a string, but got {type(self.script)}'
        if self.script:
            assert '@' not in self.script , f'script must not contain @, but got {self.script}'
        self.source = self.source.lower() if self.source else 'py'
        if self.task_id is None:
            self.task_id = self.id
        else:
            assert self.id.endswith(self.task_id) , f'task_id must be the same as id, but got {self.task_id} and {self.id}'
        self._task_db = None
        self._queue: TaskQueue | None = None
        self.script_cmd = None
        self._updates_to_sync : dict[str, Any] = {}

    def __eq__(self, other : object) -> bool:
        """Compare by ``id``; also accepts a plain string."""
        if isinstance(other, TaskItem):
            return self.id == other.id
        elif isinstance(other, str):
            return self.id == other
        return False
    
    def set_task_db(self , task_db : TaskDatabase | None = None) -> TaskItem:
        """Attach a :class:`TaskDatabase` to this item (creates one if not provided). Returns self."""
        if task_db is not None:
            self._task_db = task_db
        elif self._task_db is None:
            self._task_db = TaskDatabase()
        return self

    def set_queue(self , queue : TaskQueue | None = None) -> TaskItem:
        """Attach a :class:`TaskQueue` to this item (creates one if not provided). Returns self."""
        if queue is not None:
            self._queue = queue
        return self
    
    def set_script_cmd(self, script: Path, params: dict | None = None, mode: Base.lit.RunScriptMode = 'shell', *, persist: bool = True, **kwargs) -> TaskItem:
        """Build and attach the :class:`ScriptCmd`, persisting the resulting ``cmd`` string. Returns self."""
        self.script_cmd = ScriptCmd(script, params, mode, **kwargs)
        self.cmd = str(self.script_cmd)
        if persist:
            self.update({'cmd': self.cmd}, sync=True)
        return self

    @property
    def task_db(self) -> TaskDatabase:
        """The attached :class:`TaskDatabase`; raises if not yet set."""
        assert self._task_db is not None , 'task_db is not set'
        return self._task_db

    @property
    def queue(self) -> TaskQueue | None:
        """The attached :class:`TaskQueue` or None"""
        return self._queue

    @property
    def path(self) -> Path:
        """The script path as a :class:`~pathlib.Path` object."""
        return Path(self.script)

    @property
    def relative(self) -> Path:
        """Script path relative to the project scripts root (``PATH.scpt``)."""
        return self.absolute.relative_to(PATH.scpt)

    @property
    def absolute(self) -> Path:
        """Absolute path, resolving cross-machine path differences via the ``scripts`` segment."""
        abs_path = self.path.absolute()
        if abs_path.is_relative_to(PATH.scpt):
            return abs_path
        else:
            return PATH.scpt.joinpath(str(abs_path).split('scripts' , 1)[-1].replace('\\', '/').removeprefix('/'))

    @property
    def stem(self) -> str:
        """Human-readable script name: underscores replaced with spaces, Title Case."""
        return self.path.stem.replace('_', ' ').title()

    @property
    def time_id(self) -> int:
        """Integer POSIX timestamp used as the unique time component of ``id``."""
        return int(self.create_time)

    @property
    def id(self) -> str:
        """Unique task identifier: ``'<relative_script>@<time_id>'``, or ``''`` for anonymous tasks."""
        return f"{str(self.relative)}@{self.time_id}" if self.script else ''

    @property
    def format_path(self) -> str:
        """Human-readable breadcrumb path, e.g. ``'Data > Train Data'``."""
        return ' > '.join(re.sub(r'^\d+ ', '', p).title()
                          for p in Path(self.script_key.replace('_', ' ')).with_suffix('').parts)

    def belong_to(self , script_runner : Any) -> bool:
        """Return True if this task was launched from *script_runner*'s script."""
        return self.script == str(script_runner.script)

    def time_str(self , time_type : TimeType = 'create' , format : str = '%Y-%m-%d %H:%M:%S') -> str:
        """Return a formatted datetime string for the given time type.

        Returns ``'N/A'`` on conversion failure.
        """
        try:
            if time_type == 'create':
                return datetime.fromtimestamp(self.create_time).strftime(format)
            elif time_type == 'start':
                return datetime.fromtimestamp(self.start_time or self.create_time).strftime(format)
            elif time_type == 'end':
                return datetime.fromtimestamp(self.end_time or self.create_time).strftime(format)
        except (ValueError , TypeError):
            Logger.error(f'{time_type} time is not a number: {self.create_time}')
            return 'N/A'

    @property
    def script_key(self) -> str:
        """Unique string key matching :attr:`ScriptRunner.script_key`."""
        return self.relative.as_posix()

    @property
    def page_url(self) -> str:
        """Streamlit page URL for this task's script detail page."""
        return runs_page_url(self.script_key)
    
    @classmethod
    def create(cls, script : Base.strPath | None = None , task_db : TaskDatabase | None = None , source : RunSource | None = None ,
               queue : TaskQueue | bool | None = None) -> TaskItem:
        """Factory: create and persist a new :class:`TaskItem`.

        Parameters
        ----------
        script:
            Path to the script file.  If None, the running ``__main__`` file is
            used (useful when called from inside a backend script).
        task_db:
            Shared database; a new one is created if omitted.
        source:
            Launch origin (``'py'``, ``'bash'``, or ``'app'``).
        queue:
            A :class:`TaskQueue` to register the item with, True to use the
            active queue, or None to skip queue registration.
        """
        if script is None:
            if not is_main_process():
                item = cls('__mp_worker__' , cmd = '' , status = 'running' , start_time = timestamp() , source = source)
                item.set_task_db(task_db)   
                return item
            try:
                script = sys.modules['__main__'].__file__
                assert script , 'script is not found'
                script = os.path.abspath(script)
                cmd = ' '.join(sys.argv)
                item = cls(str(script), cmd = cmd , status = 'running' , start_time = timestamp() , source = source)
            except AttributeError as e:
                Logger.error(f'script is not found: {e}')
                return cls('', source = source)
        else:
            item = cls(str(script) , source = source)
        item.set_task_db(queue.task_db if isinstance(queue, TaskQueue) else task_db)
        return item.register(queue)

    def register(self, queue: TaskQueue | bool | None = None) -> TaskItem:
        """Persist this execution and its queue link before updating the UI cache."""
        if isinstance(queue, TaskQueue):
            self.set_task_db(queue.task_db)
            self.task_db.new_task(self, queue_id=queue.queue_id)
            self.set_queue(queue)
            queue._remember(self)
        else:
            self.set_task_db()
            queue_id = self.task_db.active_queue() if queue else None
            self.task_db.new_task(self, queue_id=queue_id)
        return self
    
    @classmethod
    def preview_cmd(cls , script : Base.strPath | None = None ,
                    source : RunSource | None = None ,
                    mode: Base.lit.RunScriptMode = 'shell' ,
                    **kwargs) -> str:
        """Build a copyable command whose recorder can register a new execution."""
        item = cls(str(script), source=source)
        kwargs.pop('task_id', None)
        return str(ScriptCmd(item.script, kwargs | {'source': item.source}, mode))
    
    @classmethod
    def load(cls , task_id: str , task_db : TaskDatabase | None = None) -> TaskItem:
        """Load a persisted :class:`TaskItem` from the database by *task_id*."""
        task_db = task_db or TaskDatabase()
        item = task_db.get_task(task_id)
        assert item is not None , f'Task {task_id} not found'
        item.set_task_db(task_db)
        return item
    
    def refresh(self) -> dict[str, Any]:
        """Refresh through the same termination rules used by Watchdog."""
        if not self.id:
            return {}
        changed = self.reload()
        if self.is_running:
            self.task_db.reconcile_stopped_tasks(task_id=self.id)
            changed.update(self.reload())
        if 'status' in changed:
            new_status = changed['status']
            Logger.only_once(f"Task {self.id} status [{new_status.upper()}]", object=self,
                             mark=f'status_{new_status}', printer='info')
            if new_status == 'error' and 'exit_error' in changed:
                Logger.stdout(f"exit_error : {changed['exit_error']}", color='lightred', indent=1)
            if changed.get('exit_files'):
                Logger.stdout(f"exit_files : {changed['exit_files']}", indent=1)
        return changed

    def check_killed(self) -> bool:
        """Reconcile the persisted execution and report an observed abnormal exit."""
        self.refresh()
        return self.is_killed

    def wait_until_running(self , * , refresh_interval : int = 1 , refresh_all_interval : int = 5 , starting_timeout : int = 20):
        """wait for running"""
        assert refresh_all_interval % refresh_interval == 0 , f'refresh_all_interval must be a multiple of refresh_interval'
        assert refresh_all_interval > 0 and refresh_interval > 0 , f'refresh_all_interval and refresh_interval must be greater than 0'
        if not self.is_starting:
            return True
        refresh_time = 0
        while self.is_starting:
            if refresh_time >= starting_timeout:
                Logger.error(f'Script {self.script} running timeout! Still starting')
                self.update({
                    'status': 'error' , 'end_time': datetime.now().timestamp() ,
                    'exit_code': 1 ,
                    'exit_error': f'Script {self.script} running timeout! Still starting'} , sync = True)
                return False
            self.refresh()
            if refresh_time % refresh_all_interval == 0:
                if self.queue is not None:
                    self.queue.refresh(backend_only = True)
                elif TaskQueue._instance is not None:
                    TaskQueue._instance.refresh(backend_only = True)
            time.sleep(refresh_interval)
            refresh_time += refresh_interval
        return True

    def wait_until_completion(self , refresh_interval : int = 1 , refresh_all_interval : int = 5 , starting_timeout : int = 20):
        """wait for complete"""
        if not self.is_running:
            return True
        refresh_time = 0
        while self.is_running:
            self.refresh()
            if refresh_time % refresh_all_interval == 0:
                if self.queue is not None:
                    self.queue.refresh(backend_only = True)
                elif TaskQueue._instance is not None:
                    TaskQueue._instance.refresh(backend_only = True)
            time.sleep(refresh_interval)
            refresh_time += refresh_interval
        return True

    def get_crash_protector(self) -> list[Base.strPath]:
        """Return paths of crash-protector marker files matching this task's ID."""
        if self.task_id is None:
            return []
        long_suffix = '.' + self.task_id.replace('/', '_') + '.'
        crashed_paths = [str(path) for path in PATH.runtime.joinpath('crash_protector').glob('*.md')]
        return [path for path in crashed_paths if long_suffix in path]
    
    def to_dict(self) -> dict[str, Any]:
        """Serialise this item to a dict, omitting None fields."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def dump(self) -> None:
        """Insert a new execution, preserving any row with the same ID."""
        self.task_db.new_task(self)
    
    def reload(self) -> dict[str, Any]:
        """reload task item status from database, return changed items"""
        if self.task_db.is_backend_updated(self.id):
            self.task_db.del_backend_updated_task(self.id)
        new_task = self.task_db.get_task(self.id)
        if new_task is None:
            return {}
        changed = {key: value for key, value in asdict(new_task).items() if value != getattr(self, key)}
        if changed:
            for key, value in changed.items():
                setattr(self, key, value)
            if 'status' in changed:
                changed = {'status' : changed['status']} | {k: v for k, v in changed.items() if k != 'status'}
            for k, v in changed.items():
                if k.endswith('_time'):
                    assert v is None or isinstance(v, float) , f'{k} must be a float, but got {type(v)}'
                    changed[k] = f'{v} ({datetime.fromtimestamp(v).strftime('%Y-%m-%d %H:%M:%S')})' if v else 'None'
        return changed

    def sync(self) -> None:
        """Flush any pending in-memory updates to the database."""
        if self._updates_to_sync:
            self.task_db.update_task(self.id , **self._updates_to_sync)
            self._updates_to_sync = {}
        
    def update(self, updates : dict[str, Any] | None = None , sync : bool = False) -> None:
        """Apply *updates* to this item's attributes and optionally persist to the database.

        Parameters
        ----------
        updates:
            Dict of attribute-name → new-value pairs.
        sync:
            If True, immediately flush to the database via :meth:`sync`.
        """
        if updates is None: 
            return
        [setattr(self, k, v) for k, v in updates.items()]
        self._updates_to_sync = self._updates_to_sync | updates
        if sync:
            self.sync()

    def kill(self) -> bool:
        """Stop a verified ordinary execution through the operator-stop service."""
        from src.automation.scheduling.operator_stop import stop_recorded_task

        current = self.task_db.get_task(self.id)
        if (current is None or not current.is_running or current.pid != self.pid
                or current.pid is None or current.start_time is None):
            return False
        try:
            created = psutil.Process(current.pid).create_time()
            if created > current.start_time:
                self.refresh()
                return False
            stop_recorded_task(self.task_db, self.id, current.pid, created, origin='Learndl Interactive')
        except (psutil.Error, OSError, sqlite3.Error, ValueError):
            return False
        self.reload()
        return True

    @classmethod
    def status_icon(cls , status : RunStatus , tag : bool = False) -> str:
        """Return a Material icon string for *status*, optionally wrapped in a colour badge."""
        if status in ['running', 'starting']:
            icon , color = ':material/arrow_forward_ios:' , 'blue'
        elif status == 'complete': 
            icon , color = ':material/check:' , 'green'
        elif status == 'error': 
            icon , color = ':material/close:' , 'red'
        elif status == 'killed':
            icon , color = ':material/cancel:' , 'violet'
        elif status == 'skipped':
            icon, color = ':material/skip_next:', 'gray'
        elif status == 'paused':
            icon , color = ':material/pause:' , 'orange'
        else: 
            raise ValueError(f"Invalid status: {status}")
        return f":{color}-badge[{icon}]" if tag else icon
    
    @property
    def status_state(self):
        if self.is_running: 
            return 'running'
        elif self.is_complete or self.status in ('paused', 'skipped'):
            return 'complete'
        elif self.is_error or self.is_killed: 
            return 'error'
        else: 
            raise ValueError(f"Invalid status: {self.status}")

    @property
    def status_title(self) -> str:
        """Human-readable title for the current status (e.g. ``'Running'``, ``'Complete'``)."""
        if self.is_running:
            return 'Running'
        elif self.is_complete:
            return 'Complete'
        elif self.is_error:
            return 'Error'
        elif self.is_killed:
            return 'Killed'
        elif self.status == 'skipped':
            return 'Skipped'
        elif self.status == 'paused':
            return 'Paused'
        else:
            raise ValueError(f"Invalid status: {self.status}")

    @property
    def status_color(self) -> str:
        """Streamlit badge colour name for the current status."""
        if self.is_running:
            return 'blue'
        elif self.is_complete:
            return 'green'
        elif self.is_error:
            return 'red'
        elif self.is_killed:
            return 'violet'
        elif self.status == 'skipped':
            return 'gray'
        elif self.status == 'paused':
            return 'orange'
        else:
            raise ValueError(f"Invalid status: {self.status}")

    @property
    def is_complete(self) -> bool:
        """True when status is ``'complete'``."""
        return self.status == 'complete'

    @property
    def is_error(self) -> bool:
        """True when status is ``'error'``."""
        return self.status == 'error'

    @property
    def is_killed(self) -> bool:
        """True when status is ``'killed'``."""
        return self.status == 'killed'

    @property
    def is_running(self) -> bool:
        """True when status is ``'running'`` or ``'starting'``."""
        return self.status in ACTIVE_STATUSES

    @property
    def is_starting(self) -> bool:
        """True when status is ``'starting'``."""
        return self.status == 'starting'

    @property
    def plain_icon(self) -> str:
        """Unicode emoji icon for the current status (suitable for plain-text output)."""
        if self.is_running:
            icon = '🔵'
        elif self.is_complete:
            icon = '✅'
        elif self.is_error:
            icon = '❌'
        elif self.is_killed:
            icon = '💀'
        elif self.status == 'skipped':
            icon = '⏭'
        elif self.status == 'paused':
            icon = '⏸'
        else:
            raise ValueError(f"Invalid status: {self.status}")
        return icon

    @property
    def icon(self) -> str:
        """Material icon string for the current status (without badge)."""
        return self.status_icon(self.status)

    @property
    def tag_icon(self) -> str:
        """Material icon string wrapped in a colour badge for the current status."""
        return self.status_icon(self.status , tag = True)

    @property
    def duration(self) -> float:
        """Elapsed seconds between start (or create) time and end (or now)."""
        start_time = self.start_time or self.create_time
        end_time = self.end_time or timestamp()
        try:
            return end_time - start_time
        except (ValueError , TypeError):
            Logger.error(f'duration is not a number: {end_time} - {start_time}')
            return 0

    @property
    def duration_str(self) -> str:
        """Human-readable duration string (e.g. ``'1m 23s'``)."""
        return Base.Elapsed(self.duration).fmtstr if self.duration > 0 else 'N/A'

    @property
    def running_str(self) -> str:
        """Streamlit-flavoured markdown summary line for display while the task is running."""
        return f"Script ***{self.format_path} @{self.time_id}*** :gray-badge[Create {self.time_str()}] :orange-badge[Source {self.source.title()}] :violet-badge[PID {self.pid}]"

    def button_str_short(self) -> str:
        """Short label used for task selector buttons (path + HH:MM:SS)."""
        return f"{self.format_path} ({self.time_str(format = '%H:%M:%S')})"

    def button_str_long(self , index : int | None = None , plain_text : bool = False) -> str:
        """Full label used for task history expanders, with status badge and source tag.

        Parameters
        ----------
        index:
            Optional 1-based index prepended to the label.
        plain_text:
            If True, return ASCII-only text (no Streamlit markdown).
        """
        if plain_text:
            if index is not None:
                s = [f"{index}." , self.plain_icon, "."]
            else:
                s = [self.plain_icon, "."]
            s += [f"{self.format_path}" , 
                  f"--Create {self.time_str()}" ,
                  f"--Status {self.status.title()}" ,
                  f"--Source {self.source.title()}"]
        else:
            s = [f"{self.tag_icon}"]
            if index is not None: 
                s += [f"{index: <2}."]
            s.append(f"{self.format_path}")
            s.append(f":gray-badge[Create {self.time_str()}]")
            s.append(f":{self.status_color}-badge[Status {self.status.title()}]")
            s.append(f":orange-badge[Source {self.source.title()}]")
        return " ".join(s)
    
    def button_help_text(self) -> str:
        """Return a single-line tooltip string with full task metadata."""
        return ' | '.join([f"ID: {self.id}" , 
                           f"PID: {self.pid}" , 
                           f"Beg: {self.time_str('start')}" , 
                           f"End: {self.time_str('end')}" , 
                           f"Dur: {self.duration_str}" ,
                           f"Exit Code: {self.exit_code}"])

    def info_list(
        self , info_type : InfoType = 'all' , sep_exit_files : bool = True
    ) -> list[tuple[str, str]]:
        """Return a list of ``(label, value)`` pairs describing this task.

        Parameters
        ----------
        info_type:
            Which group of fields to include: ``'enter'`` (ID, script, PID,
            timing), ``'exit'`` (exit code/message/files), or ``'all'`` (both).
        sep_exit_files:
            If True, each exit file gets its own row; otherwise they are joined.
        """
        self.refresh()
        enter_info : list[tuple[str, str]] = []
        if info_type in ['all' , 'enter']:
            enter_info.append(('Item ID', self.id))
            enter_info.append(('Source', self.source))
            enter_info.append(('Script Path', str(self.absolute)))
            enter_info.append(('PID', str(self.pid) if self.pid else 'N/A'))
            enter_info.append(('Create Time', self.time_str('create')))
            enter_info.append(('Start Time', self.time_str('start')))
            enter_info.append(('End Time', self.time_str('end')))
            enter_info.append(('Base.Duration', self.duration_str))
            enter_info.append(('Status', self.status))
        exit_info : list[tuple[str, str]] = []
        if info_type in ['all' , 'exit']:
            if self.exit_code is not None:
                exit_info.append(('Exit Code', f'{self.exit_code}'))
            if self.exit_error is not None:
                exit_info.append(('Exit Error', f'{self.exit_error}'))
            if self.exit_message:
                exit_info.append(('Exit Message', f'{self.exit_message}'))
            if self.exit_files:
                if sep_exit_files:
                    for i , file in enumerate(self.exit_files):
                        path = Path(file).absolute()
                        if path.is_relative_to(PATH.scpt):
                            path = path.relative_to(PATH.scpt)
                        exit_info.append((f'Exit File ({i})', f'{path}'))
                else:
                    exit_info.append(('Exit Files', '\n'.join(self.exit_files)))
        return enter_info + exit_info
        
    def dataframe(self , info_type : InfoType = 'all') -> pd.DataFrame:
        """Return task metadata as a two-column DataFrame (Item / Value)."""
        data_list = self.info_list(info_type = info_type)
        df = pd.DataFrame(data_list , columns = pd.Index(['Item', 'Value']))
        return df
    
    def run_script(self , as_workspace: str | None = None , from_workspace: str | None = None) -> TaskItem:
        """Launch the script. Its recorder owns the PID and the transition to running.

        Parameters
        ----------
        as_workspace, from_workspace:
            Forwarded to :meth:`ScriptCmd.run` for workspace-switching support.

        Returns self.
        """
        assert self.script_cmd is not None , 'script cmd is not set'
        try:
            self.script_cmd.run(as_workspace=as_workspace, from_workspace=from_workspace)
        except Exception as e:
            self.update({'status': 'error', 'exit_error': str(e), 'end_time': timestamp()} , sync = True)
            Logger.print_exc(e)
            raise
        return self
