"""Time-bounded research admission control and identity-bound checkpoint requests."""
from __future__ import annotations

from collections.abc import Callable
import json
from math import isfinite
import os
from pathlib import Path
import time
from typing import TypedDict, cast

import portalocker
import psutil

from src.shared.file_ops import atomic_json, real_tree

from .config import runtime_dir
from .process_scope import boot_id
from .run_store import RunStore

__all__ = ['ResearchPause', 'apply', 'active', 'blocks_run', 'blocks_kind', 'is_research_run',
           'checkpoint_request', 'mark_saving', 'commit_checkpoint', 'status', 'state_path', 'installed_compatible']

_RESEARCH_KINDS = frozenset({'idle', 'rl', 'non_production'})
_STAGES = frozenset({'waiting_checkpoint', 'saving', 'committed', 'unsupported', 'save_failed'})


class _Target(TypedDict):
    run_id: str
    pid: int | None
    created: float | None
    boot: str | None
    stage: str


class ResearchPause(TypedDict):
    id: str
    actor: str
    mode: str
    issued: float
    expires: float
    last_request: str
    last_issued: float
    closed: bool
    targets: dict[str, _Target]


def installed_compatible() -> bool:
    """Accept new work only after installing workers that honor both contracts."""
    from .config import installed_config

    config = installed_config() or {}
    versions = config.get('process_contracts')
    return (isinstance(versions, dict) and type(versions.get('queue')) is int and versions['queue'] >= 3
            and type(versions.get('resume_ticket')) is int and versions['resume_ticket'] >= 4)


def state_path() -> Path:
    return real_tree(runtime_dir() / 'research_pause.json')


def _lock(path: Path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return portalocker.Lock(str(path.with_suffix('.lock')), timeout=0)


def _read(path: Path) -> ResearchPause | None:
    try:
        with path.open('rb') as stream:
            raw = stream.read(65537)
    except FileNotFoundError:
        return None
    if len(raw) > 65536:
        raise ValueError('Research pause state is too large')
    data = json.loads(raw)
    if (not isinstance(data, dict) or set(data) != ResearchPause.__required_keys__
            or data['mode'] not in ('new', 'yield') or not isinstance(data['targets'], dict)
            or type(data['closed']) is not bool
            or any(not isinstance(data[key], str) for key in ('id', 'actor', 'last_request'))
            or any(type(data[key]) not in (int, float) or not isfinite(data[key])
                   for key in ('issued', 'expires', 'last_issued'))
            or not 0 < data['issued'] < data['expires'] <= data['issued'] + 240 * 60
            or any(not isinstance(target, dict) or set(target) != _Target.__required_keys__
                   or target['run_id'] != run or target['stage'] not in _STAGES
                   for run, target in data['targets'].items())):
        raise ValueError('Research pause state requires review')
    return cast(ResearchPause, data)


def active(*, now: float | None = None) -> ResearchPause | None:
    current = _read(state_path())
    moment = time.time() if now is None else now
    return current if current and not current['closed'] and moment < current['expires'] else None


def blocks_kind(kind: str) -> bool:
    return kind in _RESEARCH_KINDS and active() is not None


def blocks_run(run: dict) -> bool:
    from .training_scheduler import automatic_kind

    return is_research_run(run) and blocks_kind(automatic_kind(run))


def _target(run: dict) -> _Target:
    checkpointable = run.get('task_kind') in (None, 'rl_experiment', 'non_production_model_update', 'maintenance_resume')
    supported = checkpointable and run.get('research_pause_contract') == 1
    pid, created = run.get('pid'), run.get('process_created')
    starting = checkpointable and run.get('phase') == 'starting' and pid is None and created is None
    return {'run_id': run['id'], 'pid': pid if type(pid) is int else None,
            'created': created if type(created) in (int, float) else None,
            'boot': run.get('boot_id'), 'stage': 'waiting_checkpoint' if starting or (supported and pid and created) else 'unsupported'}


def is_research_run(run: dict) -> bool:
    from .training_scheduler import automatic_kind

    return (run.get('owner') == 'idle_worklist' and automatic_kind(run) in _RESEARCH_KINDS
            and (run.get('task_kind') != 'maintenance_resume' or 'training_priority' in run))


def apply(*, request_id: str, actor: str, issued: float, now: float, mode: str,
          minutes: int = 60, generation: str | None = None) -> dict[str, object]:
    """Serialize the pause with the idle worker's final admission transaction."""
    from .idle_worklist import queue_lock

    if mode not in ('new', 'yield', 'resume') or not 1 <= minutes <= 240:
        raise ValueError('Invalid research pause')
    path = state_path()
    with queue_lock(), _lock(path):
        previous = _read(path)
        if previous and previous['last_request'] == request_id:
            return _summary(previous, now)
        if previous and issued <= previous['last_issued']:
            raise ValueError('Research pause action has been superseded')
        if mode == 'resume':
            if not previous or previous['id'] != generation or previous['closed'] or now >= previous['expires']:
                raise ValueError('Research pause generation is no longer active')
            record: ResearchPause = {**previous, 'closed': True, 'last_request': request_id, 'last_issued': issued}
        else:
            if previous and not previous['closed'] and now < previous['expires'] and generation != previous['id']:
                raise ValueError('Confirm the current research pause generation before replacing it')
            expires = issued + minutes * 60
            if expires <= now:
                raise ValueError('Research pause already expired')
            targets = {}
            if mode == 'yield':
                targets = {run['id']: _target(run) for run in RunStore().active() if is_research_run(run)}
            if len(targets) > 128:
                raise ValueError('Research pause target list exceeds its limit')
            record = {'id': request_id, 'actor': actor, 'mode': mode, 'issued': issued, 'expires': expires,
                      'last_request': request_id, 'last_issued': issued, 'closed': False, 'targets': targets}
        atomic_json(path, record)
        return _summary(record, now)


def _matching(current: ResearchPause | None, request: dict | None = None) -> _Target | None:
    if not current or current['mode'] != 'yield' or current['closed'] or time.time() >= current['expires']:
        return None
    if request and current['id'] != request.get('id'):
        return None
    managed = os.environ.get('LEARNDL_MANAGED_RUN', '')
    target = current['targets'].get(managed)
    if target and target['stage'] == 'waiting_checkpoint' and target['pid'] is None:
        # Only a target frozen during startup may bind once. mark_saving rechecks
        # the same generation under the pause lock and persists this identity.
        row = RunStore().get(managed)
        if (row.get('phase') != 'running' or row.get('id') != managed or not is_research_run(row)
                or (target['boot'] and target['boot'] != row.get('boot_id'))):
            return None
        target = _target(row)
        current['targets'][managed] = target
    if (target is None or target['stage'] not in ('waiting_checkpoint', 'saving', 'save_failed')
            or target['pid'] != os.getpid() or target['boot'] != boot_id() or target['created'] is None):
        return None
    try:
        actual = psutil.Process().create_time()
    except psutil.Error:
        return None
    return target if abs(actual - target['created']) <= .01 else None


def checkpoint_request() -> dict | None:
    current = active()
    if current and _matching(current) is not None:
        return {'kind': 'research_pause', 'id': current['id'], 'expires_at': current['expires']}
    return None


def mark_saving(request: dict, stage: str = 'saving') -> bool:
    if stage not in _STAGES:
        raise ValueError('Invalid checkpoint stage')
    path = state_path()
    try:
        with _lock(path):
            current = _read(path)
            target = _matching(current, request)
            if current is None or target is None:
                return False
            target['stage'] = stage
            atomic_json(path, current)
            return True
    except (OSError, ValueError, portalocker.LockException):
        return False


def commit_checkpoint(request: dict, prepare: Callable[[], None]) -> bool:
    """If the generation still owns the target, record the existing resume ticket."""
    path = state_path()
    try:
        with _lock(path):
            current = _read(path)
            target = _matching(current, request)
            if current is None or target is None:
                return False
            prepare()
            target['stage'] = 'committed'
            atomic_json(path, current)
            return True
    except portalocker.LockException:
        return False


def _summary(record: ResearchPause, now: float) -> dict[str, object]:
    enabled = not record['closed'] and now < record['expires']
    store = RunStore() if record['targets'] else None
    targets = []
    for target in list(record['targets'].values())[:24]:
        phase = target['stage']
        if store:
            run = store.get(target['run_id'])
            if not run:
                phase = 'needs_review'
            elif run['phase'] in ('complete', 'success', 'skipped'):
                phase = 'completed'
            elif run['phase'] in ('deferred', 'paused') and phase == 'committed' and run.get('finished_at'):
                phase = 'released'
            elif run['phase'] in ('error', 'killed', 'cancelled', 'timed_out'):
                phase = 'needs_review'
        targets.append({'run_id': target['run_id'], 'stage': phase})
    return {'code': 'research_pause', 'generation': record['id'], 'mode': record['mode'],
            'active': enabled, 'expires_at': record['expires'], 'targets': targets,
            'target_count': len(record['targets'])}


def status(*, now: float) -> dict[str, object]:
    current = _read(state_path())
    if current is None:
        return {'code': 'research_pause', 'active': False, 'targets': [], 'target_count': 0}
    return _summary(current, now)
