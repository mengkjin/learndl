"""Timed business and system pause controls with calendar queue replay."""
from __future__ import annotations

__all__ = ['DEFAULT_MINUTES', 'MAX_MINUTES', 'PAUSE_REASON', 'paused', 'pause_scope', 'preserve_calendar_slots', 'replay_slots', 'retire_cuda_pause', 'control']

from datetime import datetime
import json
import math
from pathlib import Path
from time import time
from typing import Literal

import portalocker

from src.shared.file_ops import atomic_json
from .autofix_store import Store, state_dir
from .pause_state import (CONTRACT_CUTOVER, LEGACY_MARKER, MAX_MINUTES, PAUSE_STATE, SCOPES,
                          Pause, PauseScope, contract_cutover, read_pauses)

DEFAULT_MINUTES = 10
PAUSE_REASON = 'Watchdog automatic task starts paused by operator'
_LABELS = {'business': 'Business tasks', 'system': 'Automatic system maintenance'}


def pause_scope(task_class: str) -> PauseScope:
    return 'system' if task_class in {'git', 'autofix'} or task_class.startswith('autofix:') else 'business'


def _write(directory: Path, states: dict[PauseScope, Pause]) -> None:
    atomic_json(directory / PAUSE_STATE, states)
    (directory / LEGACY_MARKER).unlink(missing_ok=True)


def preserve_calendar_slots(directory: Path, cutoff: float) -> None:
    """Keep pre-cutoff queued dates under the admission lock."""
    with Store(directory).connect() as db:
        db.execute("""
            INSERT OR IGNORE INTO metadata (key, value)
            SELECT 'operator-replay:' || id, 'true' FROM scheduled WHERE state = 'queued' AND created < ?
        """, (cutoff,))


def retire_cuda_pause(directory: Path | None = None, *, admission_locked: bool = False) -> None:
    """Release a pre-upgrade CUDA drain, preserving its queued calendar requests."""
    from contextlib import nullcontext
    directory = directory or state_dir()
    marker = directory / 'cuda-reboot-draining.json'
    if marker.exists():
        lock = nullcontext() if admission_locked else portalocker.Lock(str(directory / 'admission.lock'), mode='r+', timeout=10)
        with lock:
            if marker.exists():
                preserve_calendar_slots(directory, time())
                marker.unlink()


def _current(directory: Path, now: float) -> dict[PauseScope, Pause]:
    states = read_pauses(directory)
    expired: list[PauseScope] = [scope for scope, state in states.items() if state['expires_at'] <= now]
    if 'business' in expired:
        preserve_calendar_slots(directory, states['business']['expires_at'])
    if expired:
        for scope in expired:
            del states[scope]
        _write(directory, states)
    return states


def paused(directory: Path | None = None, *, scope: PauseScope = 'business', admission_locked: bool = False) -> bool:
    directory = directory or state_dir()
    from .rollback_control import active

    if scope == 'business' and active(directory):
        return True
    if scope in contract_cutover(directory)[1]:
        return True
    retire_cuda_pause(directory, admission_locked=admission_locked)
    if admission_locked:
        return scope in _current(directory, time())
    state = read_pauses(directory).get(scope)
    if state is None or time() < state['expires_at']:
        return state is not None
    # The operator may extend a deadline while a worker waits for admission.
    with portalocker.Lock(str(directory / 'admission.lock'), mode='r+', timeout=10):
        return scope in _current(directory, time())


def replay_slots(store: Store) -> set[str]:
    """Queued slots retained by a pause keep their place across later overlap checks."""
    with store.connect(readonly=True) as db:
        return {row[0] for row in db.execute("""
            SELECT s.id FROM scheduled s JOIN metadata m ON m.key = 'operator-replay:' || s.id
            WHERE s.state = 'queued'
        """)}


def _description(state: Pause | None, now: float) -> str:
    if not state:
        return 'OPEN'
    deadline = datetime.fromtimestamp(state['expires_at']).astimezone()
    remaining = math.ceil((state['expires_at'] - now) / 60)
    return f'PAUSED until {deadline:%Y-%m-%d %H:%M:%S %Z} ({remaining} minutes remaining)'


def control(action: str, directory: Path | None = None, *, minutes: int = DEFAULT_MINUTES,
            scope: PauseScope | Literal['all'] = 'all', keep_later: bool = False) -> str:
    if action not in {'pause-tasks', 'resume-tasks', 'task-pause-status'}:
        raise ValueError(f'Unknown automatic task operation: {action}')
    if scope not in (*SCOPES, 'all'):
        raise ValueError(f'Unknown pause scope: {scope}')
    if action == 'pause-tasks' and (type(minutes) is not int or not 1 <= minutes <= MAX_MINUTES):
        raise ValueError(f'Pause duration must be an integer from 1 to {MAX_MINUTES} minutes.')
    directory = directory or state_dir()
    if not directory.is_dir():
        raise RuntimeError('No installed Watchdog control state on this host')
    store = Store(directory)
    scopes = SCOPES if scope == 'all' else (scope,)
    with portalocker.Lock(str(directory / 'admission.lock'), mode='r+', timeout=10):
        now = time()
        target, held = contract_cutover(directory)
        try:
            states = _current(directory, now)
        except ValueError:
            if action != 'resume-tasks' or scope != 'all':
                raise ValueError('Invalid Watchdog pause state. Use resume-tasks --scope all to reopen admission.') from None
            preserve_calendar_slots(directory, now)
            states = {}
        if action == 'resume-tasks':
            released = held.intersection(scopes)
            if released:
                from .config import runtime_dir
                from .install_request import verified_cutover

                receipt = directory.parent / 'installation/current.json'
                installation = json.loads(receipt.read_text()) if receipt.is_file() else {}
                if not verified_cutover(installation, target, runtime_dir()):
                    raise RuntimeError('The contract migration installation must be verified before resuming tasks.')
            if 'business' in scopes and ('business' in states or 'business' in released):
                preserve_calendar_slots(directory, now)
            _write(directory, {name: state for name, state in states.items() if name not in scopes})
            for name in scopes:
                states.pop(name, None)
            if released:
                held -= released
                marker = directory / CONTRACT_CUTOVER
                if held:
                    atomic_json(marker, dict(target=target, scopes=sorted(held)))
                else:
                    marker.unlink()
        elif action == 'pause-tasks':
            requested_deadline = now + minutes * 60
            for name in scopes:
                previous = states.get(name)
                started_at = previous['started_at'] if previous else now
                expires_at = max(requested_deadline, previous['expires_at']) if keep_later and previous else requested_deadline
                if expires_at > started_at + MAX_MINUTES * 60:
                    raise ValueError(f'{_LABELS[name]} deadline exceeds {MAX_MINUTES} minutes from its first pause. '
                                     'The current deadlines are unchanged.')
                states[name] = {'started_at': started_at, 'expires_at': expires_at}
            _write(directory, states)
        try:
            with portalocker.Lock(str(directory / 'gate.lock'), mode='r+', timeout=0):
                occupancy = 'idle'
        except portalocker.exceptions.AlreadyLocked:
            occupancy = 'busy (an admitted task or maintenance operation is still active)'
        status = ' | '.join(f'{_LABELS[name]}: ' + (f'HELD for contract migration {target}' if name in held
                            else _description(states.get(name), now)) for name in scopes)
        from .rollback_control import active, ROLLBACK_REASON
        if 'business' in scopes and active(directory):
            status += f' | {ROLLBACK_REASON}'
        return f'{status}. Shared execution gate: {occupancy}. Queued calendar requests: {len(store.scheduled())}.'
