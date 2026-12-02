"""Local timed pause for automatic task admission and calendar queue replay."""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
from time import time
from typing import TypedDict

import portalocker

from src.shared.file_ops import atomic_json
from .autofix_store import Store, state_dir

__all__ = ['DEFAULT_MINUTES', 'MAX_MINUTES', 'PAUSE_REASON', 'paused', 'replay_slots', 'control']

DEFAULT_MINUTES = 10
MAX_MINUTES = 240
PAUSE_REASON = 'Watchdog automatic task starts paused by operator'
_MARKER = 'automatic-tasks.paused'


class _Pause(TypedDict):
    started_at: float
    expires_at: float


def _read(marker: Path) -> _Pause | None:
    try:
        with marker.open() as stream:
            content = stream.read()
            if not content:
                started_at = os.fstat(stream.fileno()).st_mtime
                return {'started_at': started_at, 'expires_at': started_at + MAX_MINUTES * 60}
    except FileNotFoundError:
        return None
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        started_at, expires_at = data.get('started_at'), data.get('expires_at')
        if (isinstance(started_at, (int, float)) and isinstance(expires_at, (int, float))
                and not isinstance(started_at, bool) and not isinstance(expires_at, bool)
                and 0 <= started_at < expires_at <= started_at + MAX_MINUTES * 60):
            return {'started_at': started_at, 'expires_at': expires_at}
    raise ValueError('Invalid Watchdog pause state. Use Manual Resume to reopen admission.')


def _resume(directory: Path, marker: Path, cutoff: float) -> None:
    """Preserve requests queued before the cutoff while holding admission.lock."""
    if not marker.exists():
        return
    with Store(directory).connect() as db:
        db.execute("""
            INSERT OR IGNORE INTO metadata (key, value)
            SELECT 'operator-replay:' || id, 'true' FROM scheduled WHERE state = 'queued' AND created < ?
        """, (cutoff,))
    marker.unlink()


def _current(directory: Path, now: float) -> _Pause | None:
    marker = directory / _MARKER
    state = _read(marker)
    if state and now >= state['expires_at']:
        _resume(directory, marker, state['expires_at'])
        return None
    return state


def paused(directory: Path | None = None, *, admission_locked: bool = False) -> bool:
    directory = directory or state_dir()
    if admission_locked:
        return _current(directory, time()) is not None
    state = _read(directory / _MARKER)
    if state is None or time() < state['expires_at']:
        return state is not None
    # An operator may have changed the deadline while we waited for the lock.
    with portalocker.Lock(str(directory / 'admission.lock'), mode='r+', timeout=10):
        return _current(directory, time()) is not None


def replay_slots(store: Store) -> set[str]:
    """Queued slots retained by a pause keep their place across later overlap checks."""
    with store.connect(readonly=True) as db:
        return {row[0] for row in db.execute("""
            SELECT s.id FROM scheduled s JOIN metadata m ON m.key = 'operator-replay:' || s.id
            WHERE s.state = 'queued'
        """)}


def control(action: str, directory: Path | None = None, *, minutes: int = DEFAULT_MINUTES) -> str:
    if action not in {'pause-tasks', 'resume-tasks', 'task-pause-status'}:
        raise ValueError(f'Unknown automatic task operation: {action}')
    if action == 'pause-tasks' and (type(minutes) is not int or not 1 <= minutes <= MAX_MINUTES):
        raise ValueError(f'Pause duration must be an integer from 1 to {MAX_MINUTES} minutes.')
    directory = directory or state_dir()
    if not directory.is_dir():
        raise RuntimeError('No installed Watchdog control state on this host')
    store = Store(directory)
    marker = directory / _MARKER
    with portalocker.Lock(str(directory / 'admission.lock'), mode='r+', timeout=10):
        now = time()
        if action == 'resume-tasks':
            try:
                state = _read(marker)
            except ValueError:
                state = None  # Manual Resume also recovers malformed pause markers.
            _resume(directory, marker, min(now, state['expires_at']) if state else now)
        state = _current(directory, now)
        if action == 'pause-tasks':
            started_at = state['started_at'] if state else now
            expires_at = now + minutes * 60
            if expires_at > started_at + MAX_MINUTES * 60:
                raise ValueError(f'The new deadline exceeds {MAX_MINUTES} minutes from the first pause. '
                                 'The current deadline is unchanged.')
            state = {'started_at': started_at, 'expires_at': expires_at}
            atomic_json(marker, state)
        status = 'OPEN'
        if state:
            deadline = datetime.fromtimestamp(state['expires_at']).astimezone()
            remaining = math.ceil((state['expires_at'] - now) / 60)
            status = f'PAUSED until {deadline:%Y-%m-%d %H:%M:%S %Z} ({remaining} minutes remaining)'
        try:
            with portalocker.Lock(str(directory / 'gate.lock'), mode='r+', timeout=0):
                occupancy = 'idle'
        except portalocker.exceptions.AlreadyLocked:
            occupancy = 'busy (an admitted task or maintenance operation is still active)'
        return (f'Watchdog automatic task starts: {status}. Shared execution gate: {occupancy}. '
                f'Queued calendar requests: {len(store.scheduled())}.')
