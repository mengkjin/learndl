"""Serialize interface actions and recovery using the existing maintenance journal."""
from __future__ import annotations

from contextlib import contextmanager
import json

import portalocker

from src.ops.paths import ROOT

__all__ = ['DIAGNOSTIC', 'JOURNAL', 'read_record', 'interface_lock', 'interface_operation', 'interfaces_paused']

DIAGNOSTIC = ('console', 'tasks')
JOURNAL = 'version-maintenance.json'


def read_record(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def interfaces_paused(root=ROOT, key=None):
    return _paused(root / '.local_resources' / 'learndl_monitor', key)


def _paused(state, key):
    phase = read_record(state / JOURNAL).get('phase')
    return phase == 'migrating' or (phase == 'blocked' and key not in DIAGNOSTIC)


def interface_lock(state):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    return portalocker.Lock(state / 'interface-operations.lock', timeout=1)


@contextmanager
def interface_operation(state, *, key=None):
    """Serialize operator actions with interface recovery and path updates."""
    lock = interface_lock(state)
    try:
        lock.acquire()
    except portalocker.exceptions.LockException as exc:
        raise ValueError('An interface operation or version patch maintenance is in progress') from exc
    try:
        if _paused(state, key):
            raise ValueError('Version patch maintenance has paused this interface')
        yield
    finally:
        lock.release()
