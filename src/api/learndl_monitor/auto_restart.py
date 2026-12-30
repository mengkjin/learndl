"""Restart affected console workers after the checkout stays clean."""
from __future__ import annotations

from contextlib import ExitStack
from threading import Event, Lock, Thread
from time import monotonic
from typing import TypedDict

import portalocker
import psutil

from .archive_control import LegacyRegistrationMissing, probe_service_code
from src.ops.scheduling.checkout import checkout_status, clean_head
from .services import ARCHIVE_SERVICES, ROOT, STATE, Manager

__all__ = ['start_auto_restart']

_SETTLE_SECONDS = 30
_POLL_SECONDS = 5
_WORKERS = (*ARCHIVE_SERVICES.values(), 'experiments')


class _WorkerReason(TypedDict):
    pid: int
    created: float
    reason: str


class _RestartStatus(TypedDict):
    reason: str
    workers: dict[str, _WorkerReason]


def _clean_head() -> str | None:
    return clean_head(ROOT)


class _AutoRestart:
    def __init__(self, manager: Manager, stop: Event, upgrade_lock: Lock):
        self.manager = manager
        self.stop = stop
        self.upgrade_lock = upgrade_lock
        self.head: str | None = None
        self.last_clean: str | None = None
        self.evaluate_at = 0.0
        self.failed: set[tuple[str, int, float]] = set()
        self.status: _RestartStatus = {'reason': 'checking', 'workers': {}}

    def tick(self) -> None:
        head, reason = checkout_status(ROOT)
        now = monotonic()
        if head != self.head:
            if head is not None and head != self.last_clean:
                self.failed.clear()
                self.last_clean = head
            self.head = head
            self.evaluate_at = now + _SETTLE_SECONDS
            if head is not None:
                self.status = {'reason': 'settling', 'workers': {}}
        if head is None:
            self.status = {'reason': reason, 'workers': {}}
            return
        if now < self.evaluate_at:
            return
        self.evaluate_at = now + _POLL_SECONDS
        if not self.upgrade_lock.acquire(blocking=False):
            self.status = {'reason': 'upgrade', 'workers': {}}
            return
        try:
            self.restart(head)
        finally:
            self.upgrade_lock.release()

    def restart(self, head: str) -> None:
        from src.ops.monitor_lock import JOURNAL, read_record
        from src.ops.scheduling.config import runtime_dir
        from src.ops.upgrade_requests import ACTIVE, read
        from src.ops.patch_admission import CodeBusy, code_lease
        from src.ops.scheduling.desktop_status import restart_blocked
        from .desktop_upgrade import enabled

        def unchanged_checkout() -> bool:
            return not self.stop.is_set() and _clean_head() == head

        workers: dict[str, _WorkerReason] = {}

        def report(reason: str) -> None:
            # Readers of the control endpoint always see one complete observation.
            self.status = {'reason': reason, 'workers': workers.copy()}

        def note(row: dict, reason: str) -> None:
            workers[row['id']] = {'pid': row['pid'], 'created': row['created'], 'reason': reason}

        try:
            batch = self.manager.restart_status()
            if batch and batch['active']:
                return report('restarting')
            targets = []
            for row in self.manager.snapshots(_WORKERS):
                key = row['id'], row['pid'], row['created']
                if row['state'] != 'running':
                    continue
                if key in self.failed:
                    note(row, 'failed')
                    continue
                try:
                    files, verified = probe_service_code(row['id'])
                except LegacyRegistrationMissing:
                    note(row, 'unverified')
                    continue
                except (OSError, ValueError, KeyError, TypeError, psutil.Error):
                    note(row, 'unreachable')
                    continue
                if not verified:
                    note(row, 'unverified')
                elif files:
                    targets.append({'id': key[0], 'pid': key[1], 'created': key[2]})
            if not targets:
                return report('checking')
            directory = runtime_dir()
            directory.mkdir(parents=True, exist_ok=True)
            with ExitStack() as locks:
                # Match the Project Upgrade lock order through replacement startup.
                for name in ('git-worker.lock', 'install.lock'):
                    locks.enter_context(portalocker.Lock(directory / name, timeout=0, fail_when_locked=True))
                locks.enter_context(code_lease(directory, shared=True))
                if read(directory).get('phase') in ACTIVE:
                    return report('upgrade')
                if read_record(directory / 'transaction.json').get('phase') not in (None, 'complete'):
                    return report('installation')
                if read_record(STATE / JOURNAL).get('phase') in ('migrating', 'blocked'):
                    return report('patch')
                if not unchanged_checkout():
                    return report('changed')
                if restart_blocked(ROOT, directory, enabled=lambda: enabled(STATE)):
                    return report('verification')
                report('restarting')
                result = self.manager.restart_running(targets, affected=True, automatic_check=unchanged_checkout,
                                                      on_skip=note)
                if result:
                    for row in result['services'].values():
                        if row['state'] == 'failed':
                            self.failed.add((row['id'], row['pid'], row['created']))
                            note(row, 'failed')
                report('checking')
        except (CodeBusy, portalocker.exceptions.LockException):
            report('locked')
        except (ValueError, OSError):
            report('unavailable')


def start_auto_restart(manager: Manager, stop: Event, upgrade_lock: Lock) -> _AutoRestart:
    restart = _AutoRestart(manager, stop, upgrade_lock)

    def loop():
        while not stop.wait(_POLL_SECONDS):
            restart.tick()

    Thread(target=loop, name='monitor-auto-restart', daemon=True).start()
    return restart
