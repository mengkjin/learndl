"""Read-only summaries of Watchdog business scheduling for Task Center."""
from __future__ import annotations

from datetime import datetime, time as wall_time, timedelta
import json
from pathlib import Path
import subprocess
import time
from typing import NotRequired, TypedDict
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.ops.scheduling.config import schedule_slots
from src.ops.scheduling import data_maintenance
from .readonly_sqlite import read_rows as rows

__all__ = ['FILENAME', 'snapshot']

FILENAME = 'business-schedule.json'
_CALENDAR = ('daily_update', 'daily_update_force', 'weekly_update', 'production_model_update',
             'nightly_maintenance', 'rcquant_sec_none', 'announcement_update', 'storage_insights')
_SERVICES = ('daily_update', 'weekly_update', 'production_model_update', 'nightly_maintenance',
             'continuous_maintenance', 'idle_worklist', 'announcement_update', 'storage_insights')
_READ_ERRORS = (OSError, ValueError, KeyError, TypeError, ZoneInfoNotFoundError, subprocess.SubprocessError)


class _Training(TypedDict):
    schedule: str
    model: NotRequired[str]
    phase: NotRequired[str]
    retry_at: NotRequired[float]


class _Status(TypedDict):
    enabled: bool
    status: str
    last_completed_at: NotRequired[float]
    last_ended_at: NotRequired[float]
    last_outcome: NotRequired[str]
    next_at: NotRequired[float]
    interval_seconds: NotRequired[int]
    last_training: NotRequired[_Training]
    training: NotRequired[list[_Training]]
    planned: NotRequired[list[str]]


class _Snapshot(TypedDict):
    sampled_at: float
    paused_until: float | None
    services: dict[str, _Status]


def _read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def _display_name(task: str) -> str:
    return {'daily_update_force': 'daily_update', 'rcquant_sec_none': 'nightly_maintenance'}.get(task, task)


def _next(slots: set[tuple[int, int]], timezone: ZoneInfo, now: float) -> float | None:
    today = datetime.fromtimestamp(now, timezone).date()
    for offset in range(8):
        day = today + timedelta(days=offset)
        for weekday, minute in sorted(slots):
            if weekday == (day.weekday() + 1) % 7:
                planned = datetime.combine(day, wall_time(minute // 60, minute % 60), timezone)
                if planned.timestamp() > now:
                    return planned.timestamp()
    return None


def _run_rows(path: Path) -> list[dict]:
    return [json.loads(raw) for (raw,) in rows(path, """
        WITH attempts AS (
          SELECT data, CASE WHEN json_extract(data, '$.owner') = 'idle_worklist'
                           THEN 'idle_worklist'
                           WHEN json_extract(data, '$.task') = 'rcquant_sec_none'
                           THEN 'nightly_maintenance' ELSE json_extract(data, '$.task') END AS service,
                 json_extract(data, '$.phase') AS phase,
                 json_extract(data, '$.finished_at') AS finished_at
          FROM runs WHERE json_valid(data)
            AND COALESCE(json_extract(data, '$.task_kind'), '') != 'factor_sequence'
        ), ranked AS (
          SELECT data, phase, finished_at, ROW_NUMBER() OVER (
            PARTITION BY service, CASE WHEN phase IN ('complete','success') THEN 'complete'
                                      WHEN phase IN ('queued','starting','running','terminating','finalizing') THEN 'active'
                                      WHEN finished_at IS NOT NULL THEN 'ended' ELSE 'active' END
            ORDER BY finished_at DESC
          ) AS rank
          FROM attempts WHERE service IN (SELECT value FROM json_each(?))
            AND phase NOT IN ('deferred', 'unknown')
        )
        SELECT data FROM ranked WHERE rank = 1 OR
          phase IN ('queued','starting','running','terminating','finalizing')
        ORDER BY finished_at DESC, COALESCE(json_extract(data, '$.training_requested_at'),
                                           json_extract(data, '$.queued_at'),
                                           json_extract(data, '$.started_at'))
        """, (json.dumps([*_SERVICES, 'daily_update_force']),))]


def _training(path: Path, run: dict) -> _Training:
    entry: _Training = {'schedule': run['task']}
    evidence = rows(path, 'SELECT data FROM run_evidence WHERE run_id=?', (run['id'],))
    try:
        progress = json.loads(evidence[0][0]) if evidence else None
    except ValueError:
        progress = None
    completion = run.get('completion')
    model_path = ((progress.get('model_path') if isinstance(progress, dict) else None) or run.get('model_path')
                  or (completion.get('model_path') if isinstance(completion, dict) else None))
    if isinstance(model_path, str) and model_path:
        entry['model'] = Path(model_path).name
    return entry


def _planned_training(occupied: set[str]) -> list[str]:
    from src.ops.scheduling.worklist_state import WorklistState
    from src.ops.scheduling.worklists import load

    worklist, _, _ = load(automatic=True)
    names = dict.fromkeys([*WorklistState.entries(worklist), *WorklistState.requested_schedules()])
    result = []
    for name in names:
        if name in occupied or name in worklist['_blocked']:
            continue
        try:
            previous = WorklistState(name).read()
            revisions = WorklistState.revisions(name, worklist=worklist)
            if previous and previous.get('status') in {'success', 'paused'} and previous.get('revisions') == revisions:
                continue
            result.append(name)
        except _READ_ERRORS:
            continue
    return result


def _control_state(now: float) -> tuple[float | None, set[str]]:
    from src.ops.scheduling.autofix_store import state_dir
    from src.ops.scheduling.pause_state import read_pauses

    try:
        directory = state_dir()
        pause = read_pauses(directory).get('business')
    except _READ_ERRORS:
        return None, set()
    queued = {name for (name,) in rows(directory / 'ledger.sqlite', "SELECT DISTINCT task FROM scheduled WHERE state='queued'")}
    return (pause['expires_at'] if pause and pause['expires_at'] > now else None), queued


def snapshot(directory: Path, *, now: float | None = None) -> _Snapshot | None:
    """Summarize installed policy and durable outcomes without opening a writer."""
    now = time.time() if now is None else now
    try:
        config = _read(directory / 'installed.json')
        timezone = ZoneInfo(config['timezone'])
        tasks = config['tasks']
        jobs = config['watchdog']['jobs']
        calendars: dict[str, set[tuple[int, int]]] = {name: set() for name in _CALENDAR}
        for schedule in config['schedules'].values():
            name = schedule['task']
            if name in calendars and tasks.get(name, {}).get('enabled'):
                calendars[name].update(schedule_slots(schedule))
    except _READ_ERRORS:
        return None
    calendars['daily_update'].update(calendars['daily_update_force'])
    calendars['nightly_maintenance'].update(calendars['rcquant_sec_none'])
    services: dict[str, _Status] = {}
    for name in _SERVICES:
        if name == data_maintenance.TASK:
            enabled = data_maintenance.enabled(config)
        else:
            enabled = bool(jobs.get(name, {}).get('enabled') or tasks.get(name, {}).get('enabled')
                           or calendars.get(name))
        services[name] = {'enabled': enabled, 'status': 'idle' if enabled else 'disabled'}
        if next_at := _next(calendars.get(name, set()), timezone, now):
            services[name]['next_at'] = next_at
    interval = jobs.get('continuous_maintenance', {}).get('interval_seconds')
    if type(interval) is int and interval > 0:
        services['continuous_maintenance']['interval_seconds'] = interval
    database = directory / 'runs.sqlite'
    paused_until, queued_tasks = _control_state(now)
    for task in queued_tasks:
        name = _display_name(task)
        if name in services and services[name]['enabled']:
            services[name]['status'] = 'waiting'
    training = services['idle_worklist']
    training['training'] = queue = []
    for run in _run_rows(database):
        task, phase = run.get('task'), run.get('phase')
        is_training = run.get('owner') == 'idle_worklist'
        if not isinstance(task, str) or not isinstance(phase, str):
            continue
        name = 'idle_worklist' if is_training else _display_name(task)
        if name not in services:
            continue
        item = services[name]
        if phase in ('queued', 'starting', 'running', 'terminating', 'finalizing'):
            if phase != 'queued' or item['status'] != 'running':
                item['status'] = 'waiting' if phase == 'queued' else 'running'
            if is_training:
                detail = _training(database, run)
                detail['phase'] = phase
                if run.get('retry_not_before', 0) > now:
                    detail['retry_at'] = run['retry_not_before']
                queue.append(detail)
        elif finished := run.get('finished_at'):
            if 'last_ended_at' not in item:
                item.update(last_ended_at=finished, last_outcome=phase)
            if phase in ('complete', 'success') and 'last_completed_at' not in item:
                item['last_completed_at'] = finished
                if is_training:
                    item['last_training'] = _training(database, run)
    if training['enabled']:
        try:
            training['planned'] = _planned_training({entry['schedule'] for entry in queue})
        except _READ_ERRORS:
            pass
    return {'sampled_at': now, 'paused_until': paused_until, 'services': services}
