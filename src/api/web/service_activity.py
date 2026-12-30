"""Coordinate shared request activity and exclusive service restarts."""
from __future__ import annotations

from functools import wraps
from pathlib import Path

import portalocker

__all__ = ['service_activity', 'guard_service_actions']


def service_activity(state: Path, key: str, *, shared=False):
    """Exclude service actions while an automatic restart replaces their worker."""
    mode = portalocker.LOCK_SH if shared else portalocker.LOCK_EX
    return portalocker.Lock(state / f'{key}.activity.lock', timeout=0, fail_when_locked=True,
                            flags=mode | portalocker.LOCK_NB)


def guard_service_actions(state: Path, key: str, *, enabled=True):
    def decorate(method):
        if not enabled:
            return method

        @wraps(method)
        def guarded(handler):
            lock = service_activity(state, key, shared=True)
            try:
                lock.acquire()
            except portalocker.exceptions.LockException:
                return handler.reply({'error': 'A service operation is in progress. Try again shortly.'}, 409)
            try:
                return method(handler)
            finally:
                lock.release()
        return guarded
    return decorate
