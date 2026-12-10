"""Restart affected console workers after the checkout stays clean."""
from __future__ import annotations

from contextlib import ExitStack
import os
import subprocess
from threading import Event, Lock, Thread
from time import monotonic

import portalocker

from .archive_control import service_code_changes
from .services import ARCHIVE_SERVICES, ROOT, STATE, Manager

__all__ = ['start_auto_restart']

_SETTLE_SECONDS = 30
_POLL_SECONDS = 5
_WORKERS = (*ARCHIVE_SERVICES.values(), 'experiments')


def _clean_head() -> str | None:
    """Return the local revision only when Git reports a clean work tree."""
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ['git', '-C', str(ROOT), *args], stderr=subprocess.DEVNULL, timeout=5,
            env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'},
        )

    try:
        if git('status', '--porcelain=v1', '--untracked-files=all', '--ignore-submodules=none'):
            return None
        return git('rev-parse', '--verify', 'HEAD').decode().strip() or None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


class _AutoRestart:
    def __init__(self, manager: Manager, stop: Event, upgrade_lock: Lock):
        self.manager = manager
        self.stop = stop
        self.upgrade_lock = upgrade_lock
        self.head: str | None = None
        self.last_clean: str | None = None
        self.evaluate_at = 0.0
        self.failed: set[tuple[str, int, float]] = set()

    def tick(self) -> None:
        head = _clean_head()
        now = monotonic()
        if head != self.head:
            if head is not None and head != self.last_clean:
                self.failed.clear()
                self.last_clean = head
            self.head = head
            self.evaluate_at = now + _SETTLE_SECONDS
        if head is None or now < self.evaluate_at:
            return
        self.evaluate_at = now + _POLL_SECONDS
        if not self.upgrade_lock.acquire(blocking=False):
            return
        try:
            self.restart(head)
        finally:
            self.upgrade_lock.release()

    def restart(self, head: str) -> None:
        from src.automation.patch_services import JOURNAL, read_record
        from src.automation.scheduling.config import runtime_dir
        from src.automation.upgrade_requests import ACTIVE, read
        from src.automation.version_patch import CodeBusy, code_lease

        def unchanged_checkout() -> bool:
            return not self.stop.is_set() and _clean_head() == head

        try:
            batch = self.manager.restart_status()
            if batch and batch['active']:
                return
            targets = []
            for row in self.manager.snapshots(_WORKERS):
                key = row['id'], row['pid'], row['created']
                if row['state'] == 'running' and key not in self.failed and service_code_changes(
                        row['id'], started=row['created'], verified_only=True):
                    targets.append({'id': key[0], 'pid': key[1], 'created': key[2]})
            if not targets:
                return
            directory = runtime_dir()
            directory.mkdir(parents=True, exist_ok=True)
            with ExitStack() as locks:
                # Match the Project Upgrade lock order through replacement startup.
                for name in ('git-worker.lock', 'install.lock'):
                    locks.enter_context(portalocker.Lock(directory / name, timeout=0, fail_when_locked=True))
                locks.enter_context(code_lease(directory, shared=True))
                if (read(directory).get('phase') in ACTIVE
                        or read_record(directory / 'transaction.json').get('phase') not in (None, 'complete')
                        or read_record(STATE / JOURNAL).get('phase') in ('migrating', 'blocked')):
                    return
                if unchanged_checkout():
                    result = self.manager.restart_running(targets, affected=True, automatic_check=unchanged_checkout)
                    if result:
                        self.failed.update((row['id'], row['pid'], row['created'])
                                           for row in result['services'].values() if row['state'] == 'failed')
        except (CodeBusy, portalocker.exceptions.LockException, ValueError, OSError):
            return  # Locks or an unavailable control plane are retried on the next tick.


def start_auto_restart(manager: Manager, stop: Event, upgrade_lock: Lock) -> None:
    restart = _AutoRestart(manager, stop, upgrade_lock)

    def loop():
        while not stop.wait(_POLL_SECONDS):
            restart.tick()

    Thread(target=loop, name='monitor-auto-restart', daemon=True).start()
