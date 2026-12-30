"""Explicit, identity-bound operator stop of a supervised process group."""
from __future__ import annotations

__all__ = [
    'store_for',
    'prepare',
    'stop',
    'TaskStopRejected',
    'linked_scheduler_run_id',
    'stop_recorded_task',
]
from contextlib import closing
import json
import os
import sqlite3
from typing import TYPE_CHECKING

import psutil
import signal
import time
from .config import runtime_dir
from .process_scope import members, signal_members
from .run_store import RunStore
from .runtime import pin_crash_logs
from .force_install import IDENTITY

if TYPE_CHECKING:
    from src.ops.tasks.task import TaskDatabase


def store_for(kind):
    if kind == 'scheduler':
        path=runtime_dir()/'runs.sqlite'
        if not path.is_file():
            raise ValueError('Scheduler ledger is missing')
        return RunStore(path)
    raise ValueError('This managed task type does not support Monitor stop yet')


def prepare(task_id, pid, created):
    prefix,kind,run_id=task_id.split(':',2)
    if prefix!='managed':
        raise ValueError('Invalid managed identity')
    run=store_for(kind).get(run_id)
    if not run or run['phase'] not in {'running','starting','terminating'}:
        raise ValueError('Managed task has already finished')
    if run.get('pid')!=pid or run.get('process_created')!=created or not members(run):
        raise ValueError('Managed process identity changed')
    return {key:run.get(key) for key in IDENTITY}


def stop(task_id, identity, *, origin: str = "Learndl Monitor", confirmation: str | None = None,
         process_group: int | None = None):
    _,kind,run_id=task_id.split(':',2)
    store=store_for(kind)
    run=store.get(run_id)
    if not run or {key:run.get(key) for key in IDENTITY}!=identity:
        raise ValueError('Managed process identity changed since confirmation')
    processes=members(run)
    if not processes:
        raise ValueError('Managed group has already exited')
    crash_logs = {}
    if task_ids := store.links(run_id):
        from src.ops.tasks.task import TaskDatabase
        database = TaskDatabase()
        for linked_id in task_ids:
            if task := database.get_task(linked_id):
                crash_logs[linked_id] = pin_crash_logs(store, task)
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        current=json.loads(db.execute('SELECT data FROM runs WHERE id=?',(run_id,)).fetchone()[0])
        if current['phase'] not in {'running','starting','terminating'} or {key:current.get(key) for key in IDENTITY}!=identity:
            raise ValueError('Managed task changed since confirmation')
        if process_group is not None and os.getpgid(current['pid']) != process_group:
            raise ValueError('Managed process group changed since confirmation')
        if current.get('operator_stop'):
            return 'Stop already requested for the managed process group.'
        intent = dict(operator_stop=origin, suppress_auto_recovery=True, term_at=time.time())
        if confirmation is not None:
            intent['operator_confirmation'] = confirmation
        # The existing durable stop overlay survives stale writes by the live runner.
        run_intent = {**intent, 'operator_crash_pins': crash_logs}
        db.execute('INSERT OR IGNORE INTO installation_stops VALUES (?,?)',(run_id,json.dumps(run_intent)))
        current.update(run_intent,phase='terminating')
        db.execute('UPDATE runs SET data=? WHERE id=?',(json.dumps(current),run_id))
        for child_id,raw in db.execute("SELECT id,data FROM runs WHERE json_extract(data,'$.phase')='queued'").fetchall():
            child=json.loads(raw)
            if child.get('parent_run_id')==run_id:
                child_intent={**intent,'phase':'cancelled'}
                db.execute('INSERT OR IGNORE INTO installation_stops VALUES (?,?)',(child_id,json.dumps(child_intent)))
                child.update(child_intent)
                db.execute('UPDATE runs SET data=? WHERE id=?',(json.dumps(child),child_id))
    # Watchdog retains ownership and escalates to KILL after the normal grace period.
    signal_members(current,processes,signal.SIGTERM)
    return 'Stop requested for the entire managed process group; automatic recovery disabled.'


class TaskStopRejected(ValueError):
    """The selected execution no longer has a verified stop identity."""


def linked_scheduler_run_id(task_id: str) -> str | None:
    """Find the supervising run without creating a scheduler ledger."""
    path = runtime_dir() / 'runs.sqlite'
    if not path.is_file():
        return None
    with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True, timeout=2)) as db:
        row = db.execute('SELECT run_id FROM task_links WHERE task_id=?', (task_id,)).fetchone()
    return row[0] if row else None


def stop_recorded_task(
    db: TaskDatabase, task_id: str, pid: int, process_created: float, *, origin: str = 'Learndl Monitor',
) -> str:
    """Stop an ordinary task and register its operator event before sending a signal."""
    from .run_store import OPERATOR_STOP_EVENT, OPERATOR_TASK_PREFIX

    if pid <= 0 or pid == os.getpid():
        raise TaskStopRejected('Invalid target process.')
    if linked_scheduler_run_id(task_id) is not None:
        raise TaskStopRejected('Use the supervised process-group stop in Task Center.')
    current = db.get_task(task_id)
    if current is None or current.id != task_id or not current.is_running or current.pid != pid:
        raise TaskStopRejected('The task has finished or its PID changed.')
    if current.start_time is None or process_created > current.start_time:
        raise TaskStopRejected('The recorded start does not match the process creation time.')
    proc = psutil.Process(pid)
    if proc.create_time() != process_created or proc.status() not in {'running', 'sleeping', 'disk-sleep'}:
        raise TaskStopRejected('The process identity or status changed.')

    store = RunStore()
    run_id = f'{OPERATOR_TASK_PREFIX}{task_id}'
    paths = pin_crash_logs(store, current)
    logs = {task_id: paths}
    detail = f'Killed by operator from {origin}'
    run = dict(id=run_id, task=current.script, pid=pid, process_created=process_created,
               stop_requested_at=time.time(), operator_crash_logs=logs)
    if not store.event(run, OPERATOR_STOP_EVENT, detail, awaiting_exit=True):
        raise TaskStopRejected('A stop has already been requested for this task.')
    finished_at = None
    try:
        proc.terminate()
        try:
            exit_code = proc.wait(timeout=2)
        except psutil.TimeoutExpired:
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
            exit_code = proc.wait(timeout=2)
        finished_at = time.time()
        latest = db.get_task(task_id)
        if latest and latest.pid == pid:
            paths = list(dict.fromkeys([*paths, *pin_crash_logs(store, latest)]))
            logs = {task_id: paths}
            if latest.is_running:
                db.record_operator_stop(task_id, latest, end_time=finished_at,
                                        exit_code=exit_code if exit_code is not None else 1,
                                        exit_error=detail,
                                        exit_files=list(dict.fromkeys([*paths, *(latest.exit_files or [])])))
    finally:
        store.finish_operator_task(run_id, finished_at, logs)
    return f'Killed PID {pid} ({current.script}).'
