"""Read-only monitor adapter for scheduler and autofix process groups."""
from __future__ import annotations

from src.shared.model_update_activity import is_model_update, task_command

__all__ = [
    'PHASES',
    'rows', 'group_status', 'schedule_log_links',
    'snapshots',
]
import json
import re
import sqlite3
from pathlib import Path
import psutil

from src.ops.scheduling.config import entrypoint_filename_pattern

PHASES = {'queued':'starting', 'starting':'starting', 'running':'running',
          'terminating':'running', 'finalizing':'running', 'complete':'complete',
          'success':'complete', 'error':'error', 'failed':'error', 'timed_out':'error',
          'unknown':'error', 'killed':'killed', 'cancelled':'killed', 'skipped':'skipped', 'paused':'paused'}
SCHEDULE_LOG_PREFIX_BYTES = 8192
_SCHEDULE_SCRIPT = re.compile(rf'4_train/{entrypoint_filename_pattern("schedule_model")}@[0-9]+(?:@[0-9]+)?')
_SCHEDULE_CAPTURE = re.compile(
    rb'CrashProtectorCatcher (?:>>|&gt;&gt;) task_id="(' + _SCHEDULE_SCRIPT.pattern.encode('ascii') + rb')", Capturing Start'
)


def captured_script(prefix):
    matches = set(_SCHEDULE_CAPTURE.findall(prefix))
    return next(iter(matches)).decode('ascii') if len(matches) == 1 else None


def schedule_log_links(tasks, read_prefix):
    """Recover links from an explicit script run ID in older worklist logs."""
    links = {}
    scripts = {task['task_id'] for task in tasks if _SCHEDULE_SCRIPT.fullmatch(task['task_id'])}
    if scripts:
        for task in tasks:
            if (task['task_id'].startswith('managed:scheduler:') and not task.get('linked_ids')
                    and task.get('cmd') == 'watchdog / idle_worklist / scheduler'):
                key = captured_script(read_prefix(task))
                if key in scripts:
                    links[task['task_id']] = [key]
    return links


def group_status(parent, parts):
    if parent != 'complete':
        return parent
    statuses = {part['status'] for part in parts}
    for status in ('error', 'killed', 'paused', 'stale', 'running', 'starting'):
        if status in statuses:
            return status
    return 'skipped' if statuses == {'skipped'} else parent


def rows(path, query, parameters=(), *, strict=False):
    if not path.is_file():
        return []
    try:
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=2) as db:
            db.execute('PRAGMA query_only=ON')
            return db.execute(query, parameters).fetchall()
    except (sqlite3.Error, OSError):
        if strict:
            raise
        return []


def snapshots(repository, *, detail=False, task_id=None, since=None, hidden=None, tracked_ids=()):
    from .core import MONITOR_STATUS, TaskSnapshot
    scheduler = repository.runtime_dir/'scheduling/runs.sqlite'
    links = {}
    for linked_task_id, run_id in rows(scheduler, 'SELECT task_id,run_id FROM task_links', strict=since is not None):
        links.setdefault(run_id, set()).add(linked_task_id)
    # Metadata only. Never instantiate either lifecycle store (constructors may write).
    sources = [('scheduler', scheduler, 'SELECT data FROM runs')]
    if repository.autofix_path is not None:
        sources.append(('autofix', repository.autofix_path, 'SELECT data FROM fixes'))
    result = []
    for kind, path, query in sources:
        parameters = ()
        prefix = f'managed:{kind}:'
        if task_id is not None:
            if not task_id.startswith(prefix):
                continue
            if kind == 'scheduler':
                query += ' WHERE id=?'
                parameters = (task_id.removeprefix(prefix),)
        elif since is not None:
            query += " WHERE json_extract(data, '$.phase') IN ('queued','starting','running','terminating','finalizing') OR COALESCE(json_extract(data, '$.finished_at'),0)>=?"
            query += " OR id IN (SELECT value FROM json_each(?))"
            parameters = (since, json.dumps([key.removeprefix(prefix) for key in tracked_ids if key.startswith(prefix)]))
        for (raw,) in rows(path, query, parameters, strict=since is not None):
            try:
                doc = json.loads(raw)
                if not isinstance(doc, dict):
                    continue
                if not doc.get('id'):
                    continue
                identity = f'managed:{kind}:{doc["id"]}'
                if task_id is not None and task_id != identity:
                    continue
                phase = doc.get('phase')
                if phase == 'cancelled' and is_model_update(doc):
                    status = 'skipped'
                elif phase in PHASES:
                    status = PHASES[phase]
                else:
                    if hidden is not None and phase == 'deferred':
                        hidden.add(identity)
                    continue
                pid = doc.get('pid')
                created = doc.get('process_created')
                linked_ids = sorted(links.get(doc['id'], ())) if kind == 'scheduler' else []
                item = doc.get('item', {})
                started = doc.get('started_at')
                queued = doc.get('queued_at') or doc.get('created_at') or doc.get('registered_at') or started or doc.get('finished_at') or 0
                log = Path(doc['log_path']) if doc.get('log_path') else None
                if not linked_ids and kind == 'scheduler' and doc.get('owner') == 'idle_worklist' and log:
                    try:
                        with log.open('rb') as stream:
                            legacy = captured_script(stream.read(SCHEDULE_LOG_PREFIX_BYTES))
                    except OSError:
                        legacy = None
                    if legacy:
                        linked_ids = [legacy]
                alive = None
                children = ()
                if status in ('starting','running') and pid and created:
                    try:
                        proc = psutil.Process(pid)
                        alive = abs(proc.create_time()-created) < .01 and proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE
                        if detail and alive and since is None:
                            children = tuple(p.pid for p in proc.children(recursive=True))
                    except psutil.NoSuchProcess:
                        alive = False
                    except psutil.Error:
                        alive = None
                events = tuple((field, doc[field]) for field in
                               ('queued_at', 'registered_at', 'started_at', 'term_at', 'kill_at', 'exited_at', 'finished_at')
                               if isinstance(doc.get(field), (float, int))) if detail and kind == 'scheduler' else ()
                failure = None
                if detail and kind == 'scheduler' and is_model_update(doc) and phase in ('error', 'killed'):
                    evidence = next(iter(rows(path, 'SELECT data FROM run_evidence WHERE run_id=?', (doc['id'],))), None)
                    if evidence:
                        failure = json.loads(evidence[0]).get('model_update_failure')
                result.append(TaskSnapshot(
                    task_id=identity,
                    script=doc.get('script') or item.get('script') or doc.get('task') or doc['id'],
                    cmd=task_command(doc, kind),
                    create_time=float(queued), status=status, source='watchdog', pid=pid,
                    start_time=started, end_time=doc.get('finished_at'), exit_code=doc.get('returncode', doc.get('code')),
                    exit_message=doc.get('result_reason') or f'Managed phase: {phase}; '+str(doc.get('blocked_by') or ''),
                    exit_error=failure or doc.get('error'), exit_files=(log,) if detail and log else (),
                    pid_alive=alive, managed_kind=kind, managed_phase=phase,
                    process_created=created, child_pids=children, scheduler_events=events, linked_ids=tuple(linked_ids)))
            except (TypeError, ValueError, KeyError):
                # One malformed row must not hide the remaining managed processes.
                continue
    if task_id is None and since is None:
        from dataclasses import replace
        keys = {key for run in result for key in run.linked_ids}
        if keys:
            scripts = {key: dict(task_id=key, script=script, status=status)
                       for key, script, status in rows(repository.db_path,
                           f'SELECT task_id,script,{MONITOR_STATUS} FROM task_records '
                           'WHERE task_id IN (SELECT value FROM json_each(?))', (json.dumps(sorted(keys)),))}
            result = [replace(run, parts=tuple(scripts[key] for key in run.linked_ids if key in scripts))
                      if run.linked_ids else run for run in result]
    return result
