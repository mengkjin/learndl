"""Read task rows and launch evidence without opening a writable lifecycle store."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3

import psutil

from src.proj import PATH
from .contracts import ACTIVE_STATUSES as RUN_ACTIVE, FINISHED_STATUSES as RUN_FINISHED
from .launch import Launch, parse_launch
from .task import TaskDatabase

__all__ = [
    'TaskRecords', 'TaskSnapshot', 'MONITOR_STATUS', 'ACTIVE_STATUSES', 'FINISHED_STATUSES',
    'BACKGROUND_SOURCES', 'LEGACY_DAILY_SKIP', 'is_background_source', 'script_name',
]

ACTIVE_STATUSES = frozenset(RUN_ACTIVE)
FINISHED_STATUSES = frozenset(RUN_FINISHED)
BACKGROUND_SOURCES = frozenset(('bash', 'cron', 'nohup', 'systemd', 'autofix', 'watchdog'))
# Older autorun versions reported a completed-day skip as their sole error conclusion.
LEGACY_DAILY_SKIP = ('task daily_update_' + '[0-9]' * 8
                     + ' is forfeit, most likely due to finished autoupdate, skip daily update')
MONITOR_STATUS = (f"CASE WHEN status='error' AND exit_code=1 AND exit_error GLOB '{LEGACY_DAILY_SKIP}' "
                  "THEN 'skipped' ELSE status END")


@dataclass(frozen=True)
class TaskSnapshot:
    """One task record, optionally enriched with selected-detail metadata."""

    task_id: str
    script: str
    cmd: str
    create_time: float
    status: str
    source: str | None
    pid: int | None
    start_time: float | None
    end_time: float | None
    exit_code: int | None
    exit_message: str | None
    exit_error: str | None
    exit_files: tuple[Path, ...] = ()
    crash_log: Path | None = None
    pid_alive: bool | None = None
    managed_kind: str | None = None
    managed_phase: str | None = None
    process_created: float | None = None
    child_pids: tuple[int, ...] = ()
    scheduler_events: tuple[tuple[str, float], ...] = ()
    linked_ids: tuple[str, ...] = ()
    parts: tuple[dict, ...] = ()
    launch: Launch | None = None

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES

    @property
    def is_background(self) -> bool:
        return is_background_source(self.source)

    @property
    def effective_start(self) -> float:
        return self.start_time or self.create_time

    @property
    def display_status(self) -> str:
        if self.is_active and self.pid is not None and self.pid_alive is False:
            return 'stale'
        return self.status


def script_name(script: str | None) -> str:
    return (script or '').replace('\\', '/').rsplit('/', 1)[-1].casefold()


def is_background_source(source: str | None) -> bool:
    return (source or '').strip().lower() in BACKGROUND_SOURCES


def _pid_alive(pid: int | None) -> bool | None:
    if pid is None:
        return None
    try:
        return psutil.pid_exists(pid)
    except psutil.Error:
        return None


def _crash_log_path(task_id: str, runtime_dir: Path) -> Path | None:
    suffix = f'.{task_id.replace("/", "_")}.md'
    crash_dir = runtime_dir / 'crash_protector'
    if not crash_dir.is_dir():
        return None
    try:
        matches = sorted(crash_dir.glob(f'*{suffix}'), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return None
    return matches[0] if matches else None


class TaskRecords:
    """Common read-only source for local queries and remote publication."""

    def __init__(self, db_path: Path | None = None, runtime_dir: Path | None = None,
                 autofix_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else TaskDatabase.get_db_path()
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else PATH.runtime
        if autofix_path is None and runtime_dir is None:
            from src.ops.scheduling.autofix_store import state_dir
            autofix_path = state_dir()/'ledger.sqlite'
        self.autofix_path = Path(autofix_path) if autofix_path is not None else None

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f'{self.db_path.as_uri()}?mode=ro', uri=True, timeout=2)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA query_only = ON')
        connection.create_function('task_script_name', 1, script_name, deterministic=True)
        return connection

    @staticmethod
    def launch_column(connection: sqlite3.Connection) -> str:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_launch'").fetchone():
            return 'NULL AS launch'
        return ('(SELECT data FROM task_launch WHERE task_launch.task_id=task_records.task_id '
                'AND task_launch.start_time=task_records.start_time) AS launch')

    @staticmethod
    def snapshot(
        record: sqlite3.Row, *, detail: bool = False, files: tuple[Path, ...] = (),
        runtime_dir: Path | None = None,
    ) -> TaskSnapshot:
        status = record['monitor_status']
        pid = record['pid']
        return TaskSnapshot(
            launch=parse_launch(record['launch']) if 'launch' in record.keys() else None,
            task_id=record['task_id'], script=record['script'], cmd=record['cmd'],
            create_time=record['create_time'], status=status, source=record['source'], pid=pid,
            start_time=record['start_time'], end_time=record['end_time'], exit_code=record['exit_code'],
            exit_message=record['exit_message'], exit_error=record['exit_error'], exit_files=files,
            crash_log=_crash_log_path(record['task_id'], runtime_dir) if detail and runtime_dir is not None else None,
            pid_alive=_pid_alive(pid) if status in ACTIVE_STATUSES else None,
        )
