"""One bounded admission window for a validated release or experiment on scheduler v3."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time

import portalocker

from src.shared.model_update_activity import MODEL_UPDATE
from . import channels
from .run_store import RunStore
from .task_pause import paused
from .training_maintenance import publish_request
from .training_scheduler import active_admissions

__all__ = ['reserve', 'active', 'blocker', 'withdraw', 'target_changed']

_BACKOFF = 'git_upgrade_retry_at'


def target_changed(store) -> None:
    """Preserve the displaced window's cooldown after ordinary Git admission ends."""
    prior = channels.request(store, 'git')
    if prior.get('phase') == 'waiting' and (window := prior.get('window')):
        retry_at = window.get('retry_at', time.time() + channels.COOLDOWN_SECONDS)
        with store.connect() as db:
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (_BACKOFF, str(retry_at)))



def active(state: dict, now: float) -> bool:
    window = state.get('window', {})
    return (state.get('phase') == 'waiting' and state.get('version_upgrade') is True
            and window.get('start', now) <= now < min(window.get('until', 0), window.get('end', 0)))


def blocker(store, task_class: str) -> str | None:
    """Only new automatic work calls this under admission.lock."""
    if task_class not in {'data', 'research', 'independent', 'calendar', 'training'}:
        return None
    state = channels.request(store, 'git')
    if active(state, time.time()) and not paused(store.directory, scope='system', admission_locked=True):
        return f"Git upgrade priority until {state['window']['end']}"
    return None


def _in_flight(runs: list[dict]) -> str | None:
    for run in runs:
        if run.get('owner') == 'continuous_maintenance':
            continue
        if (run.get('owner') == 'idle_worklist' and not run.get('resume_request_id')
                and run.get('task_kind') in {None, 'maintenance_resume', MODEL_UPDATE, 'model_promotion', 'rl_experiment'}
                and run.get('checkpointable', True)):
            continue
        return f"Waiting for non-interruptible task {run.get('task', run['id'])}"
    return None


def reserve(store, directory: Path, before: str, target: str, kind: str, interval: int,
            recheck: Callable[[], bool]) -> str | None:
    """Called with git-worker.lock. A poll refreshes liveness but never the hard deadline."""
    runs = RunStore(directory / 'runs.sqlite')
    with portalocker.Lock(str(store.directory / 'admission.lock'), mode='r+', timeout=0):
        if paused(store.directory, scope='system', admission_locked=True) or not recheck():
            publish_request('git', directory=directory)
            withdraw(store, 'System paused or Git target changed during admission')
            return 'System paused or Git target changed during admission'
        now = time.time()
        prior = channels.request(store, 'git')
        old = prior.get('window', {})
        with store.connect(readonly=True) as db:
            row = db.execute('SELECT value FROM metadata WHERE key=?', (_BACKOFF,)).fetchone()
        displaced_until = float(row[0]) if row else 0.
        running = channels.read(store)
        tasks = runs.active()
        reason = _in_flight(tasks)
        # A launcher can already own a lane while its run row is being created.
        # Continuous maintenance shares the data lane and can yield with training.
        fits = active_admissions(directory)
        if any(not fit.get('checkpointable') for fit in fits):
            reason = 'Waiting for non-interruptible training'
        lanes = ['independent']
        if not any(run.get('owner') == 'idle_worklist' for run in tasks) and not any(
                fit.get('managed_run') and fit.get('checkpointable') for fit in fits):
            lanes.append('research')
        if not any(fit['kind'] == 'manual' and fit.get('checkpointable') for fit in fits):
            lanes.append('manual')
        if not any(run.get('owner') == 'continuous_maintenance' for run in tasks):
            lanes.append('data')
        if not reason:
            try:
                with channels.leases(store, 'git', exclusive_groups=lanes):
                    pass
            except portalocker.LockException:
                reason = 'Waiting for non-interruptible execution lease'
        if running['phase'] == 'running' and running.get('owner') != 'git':
            reason = 'Maintenance occupied'
        window = dict(old)
        if not old and displaced_until > now:
            reason = 'Git target changed before checkout'
            window.update(retry_at=displaced_until, delay=reason)
        elif old.get('retry_at', 0) > now:
            reason = old['delay']
        elif old and 'retry_at' not in old and (
                old.get('target') != target or old.get('before') != before or not active(prior, now) or reason):
            if old.get('target') != target or old.get('before') != before:
                reason = 'Git target changed before checkout'
            elif now >= old['end']:
                reason = 'Git upgrade window timed out'
            else:
                reason = reason or 'Git upgrade heartbeat expired'
            window = dict(old, until=0, retry_at=now + channels.COOLDOWN_SECONDS, delay=reason)
        elif reason:
            window = {}
        else:
            if not old or 'retry_at' in old:
                window = dict(before=before, target=target, kind=kind, start=now, end=now + channels.WAIT_SECONDS)
            window['until'] = min(window['end'], now + max(180, interval * 3))
        granted = channels.reserve(store, 'git', channels.GROUPS, now=now,
                                   version_upgrade=not reason, window=window)
        if reason or not granted:
            publish_request('git', directory=directory)
            return reason or 'Maintenance occupied'
        publish_request('git', target, directory=directory, interval=interval, until=window['until'])
        return None


def withdraw(store, reason: str) -> bool:
    """Preserve backoff across failed polls even when there is no valid remote target."""
    prior = channels.request(store, 'git')
    window = prior.get('window')
    if not window or prior.get('phase') != 'waiting':
        return False
    if 'retry_at' not in window:
        window = dict(window, until=0, retry_at=time.time() + channels.COOLDOWN_SECONDS, delay=reason)
        channels.reserve(store, 'git', channels.GROUPS, version_upgrade=False, window=window)
    return True
