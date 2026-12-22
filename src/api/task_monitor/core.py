"""Read-only task queries and lightweight monitor metadata helpers."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, TypeAlias

import psutil

from src.proj import PATH
from src.shared.model_update_activity import MODEL_UPDATE, MODEL_UPDATE_COMMAND
from src.api.task_monitor.output import parse_live_output
from src.api.task_monitor.training_titles import is_production_update_script, is_schedule_script
from src.ops.tasks.contracts import ACTIVE_STATUSES as RUN_ACTIVE, FINISHED_STATUSES as RUN_FINISHED
from src.ops.tasks.launch import Launch, parse_launch
from src.ops.tasks.task import TaskDatabase

TaskStatus: TypeAlias = Literal['running', 'complete', 'error', 'killed', 'skipped', 'paused']
TimeWindow: TypeAlias = Literal['history', 'last_day', 'last_week', 'last_month']
PageCursor: TypeAlias = tuple[float, str]

ACTIVE_STATUSES = frozenset(RUN_ACTIVE)
FINISHED_STATUSES = frozenset(RUN_FINISHED)
BACKGROUND_SOURCES = frozenset(('bash', 'cron', 'nohup', 'systemd', 'autofix', 'watchdog'))
# Older autorun versions reported a completed-day skip as their sole error conclusion.
LEGACY_DAILY_SKIP = ('task daily_update_' + '[0-9]' * 8
                     + ' is forfeit, most likely due to finished autoupdate, skip daily update')
MONITOR_STATUS = (f"CASE WHEN status='error' AND exit_code=1 AND exit_error GLOB '{LEGACY_DAILY_SKIP}' "
                  "THEN 'skipped' ELSE status END")
TIME_WINDOW_SECONDS: dict[TimeWindow, float | None] = {
    'history': None,
    'last_day': 86400,
    'last_week': 7 * 86400,
    'last_month': 30 * 86400,
}

__all__ = [
    'ACTIVE_STATUSES', 'FINISHED_STATUSES', 'PageCursor', 'WatchdogHealth',
    'TaskFilters', 'TaskMonitorRepository', 'TaskPage', 'TaskSnapshot', 'TaskStatus', 'TimeWindow',
    'is_background_source', 'read_live_log',
]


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


@dataclass(frozen=True)
class TaskPage:
    tasks: tuple[TaskSnapshot, ...]
    total: int
    next_cursor: PageCursor | None
    has_active: bool


def _script_name(script: str | None) -> str:
    return (script or '').replace('\\', '/').rsplit('/', 1)[-1].casefold()


@dataclass(frozen=True)
class TaskFilters:
    """Script name substring and half-open time ranges in Unix seconds."""

    script: str = ''
    started: tuple[float | None, float | None] = (None, None)
    ended: tuple[float | None, float | None] = (None, None)
    display_names: dict[str, str] = field(default_factory=dict)
    keywords: tuple[str, ...] = ()
    category: int | None = None

    def matches(self, task: TaskSnapshot) -> bool:
        return self.matches_summary(task.script, task.parts, task.effective_start, task.end_time, task.task_id, cmd=task.cmd)

    def names(self, task_id, script, parts):
        return (_script_name(self.display_names.get(task_id)), _script_name(script),
                *(_script_name(part['script']) for part in parts))

    def category_of(self, task_id, script, parts=(), *, cmd=None):
        if cmd == MODEL_UPDATE_COMMAND and MODEL_UPDATE in self.keywords:
            return self.keywords.index(MODEL_UPDATE)
        names = self.names(task_id, script, parts)
        return next((index for index, keyword in enumerate(self.keywords)
                     if any(keyword in name for name in names)), len(self.keywords))

    def matches_summary(self, script, parts, start, end, task_id=None, *, cmd=None) -> bool:
        search = self.script.casefold()
        if search:
            activity = cmd == MODEL_UPDATE_COMMAND and (search in MODEL_UPDATE or search in '非生产模型更新')
            if not activity and not any(search in name for name in self.names(task_id, script, parts)):
                return False
        if self.category is not None and self.category_of(task_id, script, parts, cmd=cmd) != self.category:
            return False
        for value, (lower, upper) in ((start, self.started), (end, self.ended)):
            if lower is not None and (value is None or value < lower):
                return False
            if upper is not None and (value is None or value >= upper):
                return False
        return True

    def add_sql_conditions(self, where: list[str], params: list[object]) -> None:
        if self.script:
            search = self.script.casefold()
            named = [task_id for task_id, name in self.display_names.items() if search in _script_name(name)]
            if named:
                where.append('(instr(task_script_name(script), ?) > 0 OR task_id IN (SELECT value FROM json_each(?)))')
                params.extend((search, json.dumps(named)))
            else:
                where.append('instr(task_script_name(script), ?) > 0')
                params.append(search)
        if self.category is not None:
            where.append('task_list_category(task_id, script) = ?')
            params.append(self.category)
        for column, (lower, upper) in (
            ('COALESCE(NULLIF(start_time, 0), create_time)', self.started), ('end_time', self.ended),
        ):
            if lower is not None:
                where.append(f'{column} >= ?')
                params.append(lower)
            if upper is not None:
                where.append(f'{column} < ?')
                params.append(upper)

    def bind_category(self, connection):
        connection.create_function('task_list_category', 2, self.category_of, deterministic=True)


@dataclass(frozen=True)
class WatchdogHealth:
    last_run: float | None
    stale: bool
    payload: dict[str, object]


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


def read_live_log(path: Path | None, *, max_bytes: int = 512 * 1024, max_lines: int = 500) -> str:
    """Backward-compatible plain-text live tail."""
    return parse_live_output(path, 'text', max_bytes=max_bytes, max_lines=max_lines)


class TaskMonitorRepository:
    """Read task metadata without mutating lifecycle state."""

    def __init__(self, db_path: Path | None = None, runtime_dir: Path | None = None,
                 autofix_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else TaskDatabase.get_db_path()
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else PATH.runtime
        if autofix_path is None and runtime_dir is None:
            from src.ops.scheduling.autofix_store import state_dir
            autofix_path = state_dir()/'ledger.sqlite'
        self.autofix_path = Path(autofix_path) if autofix_path is not None else None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f'{self.db_path.as_uri()}?mode=ro', uri=True, timeout=2)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA query_only = ON')
        connection.create_function('task_script_name', 1, _script_name, deterministic=True)
        return connection

    @staticmethod
    def launch_column(connection: sqlite3.Connection) -> str:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_launch'").fetchone():
            return 'NULL AS launch'
        return ('(SELECT data FROM task_launch WHERE task_launch.task_id=task_records.task_id '
                'AND task_launch.start_time=task_records.start_time) AS launch')

    @staticmethod
    def _database_statuses(statuses: set[TaskStatus]) -> tuple[str, ...]:
        result: list[str] = []
        for status in ('running', 'complete', 'error', 'killed', 'skipped', 'paused'):
            if status not in statuses:
                continue
            result.extend(RUN_ACTIVE if status == 'running' else (status,))
        return tuple(result)

    @staticmethod
    def _script_conditions(statuses, hidden):
        # Use the indexed, stored status unless the filter distinguishes historical skips from errors.
        status_column = MONITOR_STATUS if ('skipped' in statuses) != ('error' in statuses) else 'status'
        where = [f"{status_column} IN ({','.join('?' for _ in statuses)})"]
        params: list[object] = list(statuses)
        if hidden:
            where.append('task_id NOT IN (SELECT value FROM json_each(?))')
            params.append(json.dumps(hidden))
        return where, params

    @staticmethod
    def _cutoff(window: TimeWindow, now: float | None) -> float | None:
        seconds = TIME_WINDOW_SECONDS[window]
        return None if seconds is None else (time.time() if now is None else now) - seconds

    @staticmethod
    def _snapshot(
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

    def _managed_tasks(self, *, detail=False, task_id=None, since=None, hidden=None, tracked_ids=()):
        from .managed import snapshots
        return snapshots(self, detail=detail, task_id=task_id, since=since, hidden=hidden, tracked_ids=tracked_ids)

    def _grouped_runs(self):
        from .managed import group_status
        runs, hidden = [], []
        for task in self._managed_tasks():
            if task.parts:
                scheduler = dict(task_id=task.task_id, script=task.script, status=task.display_status)
                hidden.extend(part['task_id'] for part in task.parts)
                task = replace(task, status=group_status(task.status, task.parts), parts=(scheduler, *task.parts))
            runs.append(task)
        return runs, hidden

    def known_task_ids(self, task_ids, *, grouped):
        """Find matching local records before applying a status or date filter."""
        from .managed import rows
        runs, children = grouped
        managed_ids = {task.task_id for task in runs}.union(children)
        scripts = task_ids - managed_ids
        matches = rows(self.db_path, 'SELECT task_id FROM task_records WHERE task_id IN (SELECT value FROM json_each(?))',
                       (json.dumps(sorted(scripts)),)) if scripts else ()
        return (task_ids & managed_ids) | {task_id for (task_id,) in matches}

    def scheduled_attempts(self):
        """Fetch candidate training attempts across the local history."""
        if not self.db_path.is_file():
            return ()
        try:
            with self._connect() as connection:
                connection.create_function('has_model_title', 1, lambda script: is_schedule_script(script)
                                           or is_production_update_script(script), deterministic=True)
                records = connection.execute(
                    f'SELECT *, {MONITOR_STATUS} AS monitor_status FROM task_records WHERE has_model_title(script)',
                ).fetchall()
        except sqlite3.Error:
            return ()
        return tuple(self._snapshot(record) for record in records)

    def category_summary(self, statuses, filters, *, grouped, by_end):
        """Count tasks and find the latest timestamp per category before pagination."""
        runs, hidden = grouped
        counts = [0] * (len(filters.keywords) + 1)
        latest = [0.] * len(counts)
        for task in runs:
            if ('running' if task.is_active else task.status) in statuses and filters.matches(task):
                index = filters.category_of(task.task_id, task.script, task.parts, cmd=task.cmd)
                counts[index] += 1
                stamp = task.end_time if by_end else task.effective_start
                latest[index] = max(latest[index], stamp or 0)
        database_statuses = self._database_statuses(statuses)
        if not database_statuses or not self.db_path.is_file():
            return counts, latest
        where, params = self._script_conditions(database_statuses, hidden)
        filters.add_sql_conditions(where, params)
        stamp_column = 'end_time' if by_end else 'COALESCE(NULLIF(start_time, 0), create_time)'
        try:
            with self._connect() as connection:
                filters.bind_category(connection)
                rows = connection.execute(
                    f'SELECT task_list_category(task_id, script) AS category, COUNT(*), MAX({stamp_column}) FROM task_records '
                    f'WHERE {" AND ".join(where)} GROUP BY category', params,
                ).fetchall()
        except sqlite3.Error:
            return counts, latest
        for category, count, stamp in rows:
            counts[category] += count
            latest[category] = max(latest[category], stamp or 0)
        return counts, latest

    def list_tasks(self, *, statuses=None, window: TimeWindow = 'last_day', cursor=None, limit=50,
                   now=None, filters: TaskFilters = TaskFilters(), by_end=False, include_cursor=False, grouped=None):
        """Merge script rows and managed groups with one stable pagination cursor."""
        selected = {'running','complete','error','killed','skipped','paused'} if statuses is None else statuses
        cutoff = self._cutoff(window, now)
        runs, hidden = self._grouped_runs() if grouped is None else grouped
        def order(task):
            return ((task.end_time or 0) if by_end else task.effective_start, task.task_id)

        managed = [t for t in runs
                   if ('running' if t.is_active else t.status) in selected
                   and (cutoff is None or t.is_active or t.effective_start >= cutoff)
                   and filters.matches(t)]
        base = self._list_script_tasks(statuses=statuses, window=window, cursor=cursor,
                                       limit=limit+1, now=now, filters=filters, hidden=hidden,
                                       by_end=by_end, include_cursor=include_cursor)
        visible = [t for t in managed if cursor is None or order(t) < cursor
                   or (include_cursor and order(t) == cursor)]
        combined = sorted([*base.tasks, *visible], key=order, reverse=True)
        more = len(combined)>limit or base.next_cursor is not None
        tasks = tuple(combined[:limit])
        next_cursor = order(tasks[-1]) if more and tasks else None
        return TaskPage(tasks,base.total+len(managed),next_cursor,any(t.is_active for t in tasks))

    def _list_script_tasks(
        self, *, statuses: set[TaskStatus] | None = None, window: TimeWindow = 'last_day',
        cursor: PageCursor | None = None, limit: int = 50, now: float | None = None,
        filters: TaskFilters = TaskFilters(), hidden=(), by_end=False, include_cursor=False,
    ) -> TaskPage:
        """Return one metadata-only page using a stable descending cursor."""
        if not self.db_path.is_file():
            return TaskPage((), 0, None, False)
        selected: set[TaskStatus] = (
            {'running', 'complete', 'error', 'killed', 'skipped', 'paused'}
            if statuses is None
            else statuses
        )
        database_statuses = self._database_statuses(selected)
        if not database_statuses:
            return TaskPage((), 0, None, False)
        where, params = self._script_conditions(database_statuses, hidden)
        if (cutoff := self._cutoff(window, now)) is not None:
            where.append("(COALESCE(start_time, create_time) >= ? OR status IN ('starting','running'))")
            params.append(cutoff)
        filters.add_sql_conditions(where, params)
        count_where = list(where)
        count_params = list(params)
        order_time = 'COALESCE(end_time, 0)' if by_end else 'COALESCE(start_time, create_time)'
        if cursor is not None:
            comparison = '<=' if include_cursor else '<'
            where.append(f'({order_time}, task_id) {comparison} (?, ?)')
            params.extend(cursor)
        where_sql = ' AND '.join(where)
        query = f"""
            SELECT task_id, script, cmd, create_time, {MONITOR_STATUS} AS monitor_status, source, pid, start_time,
                   end_time, exit_code, exit_message, exit_error, {{launch_column}}
            FROM task_records
            WHERE {where_sql}
            ORDER BY {order_time} DESC, task_id DESC
            LIMIT ?
        """
        count_query = f"SELECT COUNT(*) FROM task_records WHERE {' AND '.join(count_where)}"
        try:
            with self._connect() as connection:
                if filters.category is not None:
                    filters.bind_category(connection)
                total = int(connection.execute(count_query, count_params).fetchone()[0])
                records = connection.execute(query.format(launch_column=self.launch_column(connection)),
                                             (*params, limit + 1)).fetchall()
        except sqlite3.Error:
            return TaskPage((), 0, None, False)
        has_more = len(records) > limit
        records = records[:limit]
        tasks = tuple(self._snapshot(record) for record in records)
        next_cursor = None
        if has_more and tasks:
            last = tasks[-1]
            next_cursor = ((last.end_time or 0) if by_end else last.effective_start, last.task_id)
        return TaskPage(tasks, total, next_cursor, any(task.is_active for task in tasks))

    def get_task(self, task_id: str) -> TaskSnapshot | None:
        """Load exit files and crash metadata for one selected task only."""
        if task_id.startswith('managed:'):
            return next((t for t in self._managed_tasks(detail=True, task_id=task_id) if t.task_id==task_id), None)
        if not self.db_path.is_file():
            return None
        try:
            with self._connect() as connection:
                record = connection.execute(f'SELECT *, {self.launch_column(connection)}, {MONITOR_STATUS} AS monitor_status FROM task_records WHERE task_id = ?', (task_id,)).fetchone()
                if record is None:
                    return None
                files = tuple(
                    Path(row['file_path']) for row in connection.execute(
                        'SELECT file_path FROM task_exit_files WHERE task_id = ? ORDER BY id', (task_id,),
                    ).fetchall()
                )
        except sqlite3.Error:
            return None
        return self._snapshot(record, detail=True, files=files, runtime_dir=self.runtime_dir)

    def status_counts(
        self, *, statuses: set[TaskStatus] | None = None, window: TimeWindow = 'last_day',
        now: float | None = None, filters: TaskFilters = TaskFilters(), grouped=None,
    ) -> dict[str, int]:
        """Count logical monitor statuses without loading task rows."""
        selected: set[TaskStatus] = (
            {'running', 'complete', 'error', 'killed', 'skipped', 'paused'}
            if statuses is None
            else statuses
        )
        database_statuses = self._database_statuses(selected)
        counts = {status: 0 for status in ('running', 'complete', 'error', 'killed', 'skipped', 'paused')}
        cutoff = self._cutoff(window, now)
        runs, hidden = self._grouped_runs() if grouped is None else grouped
        for task in runs:
            logical = 'running' if task.is_active else task.status
            if (logical in selected and (cutoff is None or task.is_active or task.effective_start >= cutoff)
                    and filters.matches(task)):
                counts[logical] += 1
        if not self.db_path.is_file() or not database_statuses:
            return counts
        where, params = self._script_conditions(database_statuses, hidden)
        if (cutoff := self._cutoff(window, now)) is not None:
            where.append("(COALESCE(start_time, create_time) >= ? OR status IN ('starting','running'))")
            params.append(cutoff)
        filters.add_sql_conditions(where, params)
        try:
            with self._connect() as connection:
                if filters.category is not None:
                    filters.bind_category(connection)
                rows = connection.execute(
                    f"SELECT {MONITOR_STATUS} AS monitor_status, COUNT(*) AS count FROM task_records WHERE {' AND '.join(where)} GROUP BY monitor_status",
                    params,
                ).fetchall()
        except sqlite3.Error:
            return counts
        for row in rows:
            logical = 'running' if row['monitor_status'] in ACTIVE_STATUSES else row['monitor_status']
            counts[logical] += int(row['count'])
        return counts

    def watchdog_health(
        self, job_name: str, stale_after_seconds: float,
    ) -> WatchdogHealth:
        """Read one watchdog job heartbeat without mutating the task database."""
        heartbeat = self.runtime_dir / 'task_watchdog' / 'state.json'
        independent = False
        config_path = self.runtime_dir / 'scheduling' / 'installed.json'
        if config_path.exists():
            try:
                configuration = json.loads(config_path.read_text())
                maintenance = configuration['watchdog']
                independent = configuration.get('scheduler_version', 1) >= 2 and job_name in {
                    'email_outbox', 'cli_recovery', 'task_monitor_cache'}
                if independent:
                    heartbeat = self.runtime_dir / 'scheduling' / 'auxiliary' / f'{job_name}.json'
                options = maintenance['jobs'].get(job_name, {})
                if not options.get('enabled', False):
                    return WatchdogHealth(None, False, {'disabled': True})
                stale_after_seconds = max(3 * maintenance['tick_seconds'], 2 * options['interval_seconds'])
            except (OSError, ValueError, TypeError, KeyError):
                return WatchdogHealth(None, True, {'configuration_error': True})
        try:
            payload = json.loads(heartbeat.read_text(encoding='utf-8'))
            job = payload if independent else payload['jobs'][job_name]
            last_run = float(job['last_success_at'])
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return WatchdogHealth(None, True, {})
        return WatchdogHealth(last_run, time.time() - last_run > stale_after_seconds, job)
