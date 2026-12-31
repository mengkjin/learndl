"""Persist run identity, task links, stop overrides and notification receipts in runs.sqlite."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import TypedDict

from src.shared.model_update_activity import is_model_update

from .config import runtime_dir

__all__ = [
    'has_model_update_identity', 'RunStore', 'active_runs', 'OPERATOR_STOP_EVENT', 'OPERATOR_TASK_PREFIX', 'register_task', 'record_script_email',
    'timeout_override', 'timeout_task_ids', 'operator_task_stop_ids', 'timeout_message', 'nightly_hard_deadline',
]


def has_model_update_identity(run: dict) -> bool:
    """Only identified automatic runs use per-model receipts instead of generic run events."""
    return bool(run.get('model_update_work_id') and is_model_update(run))


class _TimeoutOverride(TypedDict, total=False):
    status: str
    end_time: float
    exit_code: int
    exit_error: str


OPERATOR_STOP_EVENT = 'operator_stopped'
OPERATOR_TASK_PREFIX = 'task-center-stop:'
_AWAITING_OPERATOR_EXIT = -2


def _active_rows(connection: sqlite3.Connection, *, has_stops: bool) -> list[dict]:
    # Stop overrides must be observed in the same snapshot as the run rows.
    columns = 'runs.data, installation_stops.data' if has_stops else 'runs.data, NULL'
    join = 'LEFT JOIN installation_stops USING (id)' if has_stops else ''
    rows = connection.execute(f"""
        SELECT {columns} FROM runs {join}
        WHERE json_extract(runs.data, '$.phase') IN ('starting','running','terminating','finalizing')
    """)
    return [dict(json.loads(raw), **json.loads(stop)) if stop is not None else json.loads(raw)
            for raw, stop in rows]


def active_runs(path: Path | None = None) -> list[dict]:
    """Read active runs without initializing a ledger. Only a missing file means no runs."""
    path = path if path is not None else runtime_dir() / 'runs.sqlite'
    try:
        path.lstat()
    except FileNotFoundError:
        return []
    with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True, timeout=15)) as connection:
        connection.execute('BEGIN')
        has_stops = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='installation_stops'"
        ).fetchone() is not None
        return _active_rows(connection, has_stops=has_stops)


class RunStore:
    def __init__(self, path: Path | None = None):
        self.path = path or runtime_dir() / 'runs.sqlite'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript('''
                CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS installation_stops (id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS task_links (task_id TEXT PRIMARY KEY, run_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, body TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS script_mail (
                    run_id TEXT NOT NULL, outcome TEXT NOT NULL, sent_at REAL NOT NULL,
                    PRIMARY KEY(run_id, outcome)
                );
                CREATE TABLE IF NOT EXISTS run_evidence (run_id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS runs_phase ON runs(json_extract(data, '$.phase'));
            ''')

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=15)

    def put(self, run: dict) -> None:
        with self.connect() as connection:
            stop = connection.execute('SELECT data FROM installation_stops WHERE id=?', (run['id'],)).fetchone()
            if stop:
                run = dict(run, **json.loads(stop[0]))
            connection.execute('INSERT INTO runs VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data', (run['id'], json.dumps(run)))

    def get(self, run_id: str) -> dict:
        with self.connect() as connection:
            row = connection.execute('SELECT data FROM runs WHERE id=?', (run_id,)).fetchone()
        return self._with_stop(json.loads(row[0])) if row else {}

    def active(self) -> list[dict]:
        with closing(self.connect()) as connection:
            return _active_rows(connection, has_stops=True)

    def owned(self, owner: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute("SELECT data FROM runs WHERE json_extract(data, '$.owner')=? ORDER BY rowid", (owner,)).fetchall()
        return [self._with_stop(json.loads(row[0])) for row in rows]

    def _with_stop(self, run):
        with self.connect() as db:
            stop = db.execute('SELECT data FROM installation_stops WHERE id=?', (run['id'],)).fetchone()
        return dict(run, **json.loads(stop[0])) if stop else run

    def link(self, task_id: str, run_id: str) -> None:
        with self.connect() as connection:
            connection.execute('INSERT OR IGNORE INTO task_links VALUES (?, ?)', (task_id, run_id))

    def links(self, run_id: str) -> list[str]:
        with self.connect() as connection:
            return [row[0] for row in connection.execute('SELECT task_id FROM task_links WHERE run_id=?', (run_id,))]

    def event(self, run: dict, kind: str, detail: str, *, awaiting_exit: bool = False) -> bool:
        if kind in {'started', 'finished'} and has_model_update_identity(run):
            if kind != 'started':
                return False
            with self.connect() as connection:
                connection.execute('INSERT OR IGNORE INTO events VALUES (?,?, -1)',
                                   (f'{run["id"]}:started', json.dumps(dict(run=run, detail=detail, kind=kind))))
            return False
        body = json.dumps({'run': run, 'detail': detail, 'kind': kind})
        with self.connect() as connection:
            inserted = connection.execute('INSERT OR IGNORE INTO events(id,body,sent) VALUES (?,?,?)',
                                          (f'{run["id"]}:{kind}', body, _AWAITING_OPERATOR_EXIT if awaiting_exit else 0))
            return inserted.rowcount == 1

    def pending_operator_stops(self) -> list[dict]:
        """Read pending requests without changing any delivery or process state."""
        with self.connect() as connection:
            rows = connection.execute('SELECT body FROM events WHERE sent=?', (_AWAITING_OPERATOR_EXIT,)).fetchall()
        return [json.loads(body)['run'] for (body,) in rows]

    def finish_operator_task(self, run_id: str, finished_at: float | None,
                             logs: dict[str, list[str]] | None = None) -> None:
        event_id = f'{run_id}:{OPERATOR_STOP_EVENT}'
        with self.connect() as connection:
            if finished_at is not None:
                connection.execute("""
                    UPDATE events SET sent=0, body=json_set(body, '$.run.finished_at', ?, '$.run.operator_crash_logs',
                        coalesce(json(?), json_extract(body, '$.run.operator_crash_logs')))
                    WHERE id=? AND sent=?
                """, (finished_at, json.dumps(logs) if logs is not None else None, event_id, _AWAITING_OPERATOR_EXIT))
            else:
                connection.execute('DELETE FROM events WHERE id=? AND sent=?', (event_id, _AWAITING_OPERATOR_EXIT))


def record_script_email(*, success: bool) -> None:
    """Receipt after SMTP success, separate from concurrently updated run state."""
    run_id = os.getenv('LEARNDL_MANAGED_RUN')
    if not run_id:
        return
    store = RunStore()
    run = store.get(run_id)
    if run.get('pid') != os.getpid() or not (run.get('owner') == 'idle_worklist' or run.get('schedule_config')):
        return
    with store.connect() as connection:
        connection.execute('INSERT OR REPLACE INTO script_mail VALUES (?, ?, ?)',
                           (run_id, 'success' if success else 'error', time.time()))


def register_task(task_id: str) -> None:
    run_id = os.getenv('LEARNDL_MANAGED_RUN')
    if not run_id:
        return
    store = RunStore()
    run = store.get(run_id)
    if run and os.getsid(0) == run['pid']:
        store.link(task_id, run_id)


def timeout_override(task_id: str) -> _TimeoutOverride:
    """A late recorder exit cannot overwrite a confirmed timeout outcome."""
    path = runtime_dir() / 'runs.sqlite'
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True, timeout=2)) as connection:
        row = connection.execute('SELECT data FROM runs JOIN task_links ON runs.id=task_links.run_id WHERE task_id=?', (task_id,)).fetchone()
    if row:
        run = json.loads(row[0])
        if run['phase'] in {'killed', 'finalizing'}:
            return {'status': 'killed', 'end_time': run['finished_at'], 'exit_code': -9 if run.get('kill_at') else -15,
                    'exit_error': timeout_message(run)}
    return {}


def nightly_hard_deadline(run: dict) -> float | None:
    """Use the admitted window even if child creation crosses its cutoff."""
    deadline = run.get('hard_deadline')
    cutoff = run.get('nightly_cutoff')
    admitted = run.get('nightly_admitted_at')
    if admitted is None:  # Older runners recorded only the child start time.
        admitted = run.get('process_created', run.get('started_at'))
    if cutoff is not None and admitted is not None and admitted >= cutoff:
        return None
    return deadline


def timeout_message(run: dict) -> str:
    if run.get('operator_stop'):
        return f"Stopped by {run['operator_stop']}; automatic recovery disabled"
    if run.get('installation_stop'):
        return f"Stopped for installation {run['installation_stop']}; automatic recovery disabled"
    if run.get('maintenance_head') and run.get('checkpoint_timeout'):
        last = run.get('last_checkpoint', {})
        return (f'Continuous maintenance exceeded 15 minutes without a safe checkpoint. '
                f'Git {run["maintenance_head"]}, run {run["id"]}, last checkpoint {last}')
    if nightly_hard_deadline(run) is not None:
        return f'Nightly maintenance forcibly stopped after its checkpoint grace period; run {run["id"]}'
    limit = run.get('progress_timeout_seconds') or run.get('timeout_seconds')
    condition = 'without output' if run.get('progress_timeout_seconds') else 'elapsed'
    return f'TIMEOUT: exceeded {limit} seconds {condition}; run {run["id"]}'


def operator_task_stop_ids(store: RunStore | None = None) -> set[str]:
    """Ordinary tasks with an operator event owned by the watchdog mail queue."""
    if store is None:
        path = runtime_dir() / 'runs.sqlite'
        if not path.is_file():
            return set()
        store = RunStore(path)
    with store.connect() as connection:
        rows = connection.execute('SELECT id FROM events WHERE id LIKE ?', (f'{OPERATOR_TASK_PREFIX}%',)).fetchall()
    return {event_id.removeprefix(OPERATOR_TASK_PREFIX).removesuffix(f':{OPERATOR_STOP_EVENT}') for (event_id,) in rows}


def timeout_task_ids() -> set[str]:
    """Exclude tasks whose termination mail is owned by another watchdog event."""
    path = runtime_dir() / 'runs.sqlite'
    if not path.exists():
        return set()
    store = RunStore(path)
    with store.connect() as connection:
        rows = connection.execute('SELECT task_id,data FROM task_links JOIN runs ON runs.id=task_links.run_id').fetchall()
    return operator_task_stop_ids(store) | {
        task_id for task_id, data in rows
        if ('term_at' in (run := json.loads(data)) or run.get('owner') == 'idle_worklist'
            or run.get('task') == 'production_model_update')
    }
