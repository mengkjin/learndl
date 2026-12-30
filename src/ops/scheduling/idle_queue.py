"""Shared identity, settings and nonblocking lock for the automatic research queue."""
from __future__ import annotations

import portalocker

from .config import installed_config, runtime_dir

__all__ = ['OWNER', 'ACTIVE', 'settings', 'queue_lock']

OWNER = 'idle_worklist'
ACTIVE = {'queued', 'starting', 'running', 'terminating', 'finalizing'}


def settings() -> dict:
    config = installed_config() or {}
    return config.get('watchdog', {}).get('jobs', {}).get(OWNER, {})


def queue_lock() -> portalocker.Lock:
    directory = runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return portalocker.Lock(str(directory / 'idle_queue.lock'), timeout=0)
