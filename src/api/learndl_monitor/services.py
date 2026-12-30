"""Coordinate manual and automatic console operations across registered workers."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext, suppress
from functools import wraps
import json
from pathlib import Path
import secrets
import threading
from urllib.request import Request
from urllib.parse import urlsplit

import portalocker
import psutil

from src.ops.dashboard_processes import DashboardProcesses
from src.ops.monitor_services import (
    SERVICE_GROUPS, ServiceGroup,
    ARCHIVE_SERVICES, HEALTH_SERVICES, MODEL_SERVICES, SERVICES, ServiceProcesses, open_loopback, stop_processes,
)
from src.ops.paths import ROOT, MONITOR_STATE as STATE

__all__ = [
    'ROOT', 'STATE', 'SERVICES', 'MODEL_SERVICES', 'ARCHIVE_SERVICES', 'SERVICE_GROUPS',
    'ServiceGroup', 'Manager', 'open_loopback', 'stop_processes', 'service_activity', 'guard_service_actions',
]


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


class _ServiceBusy(ValueError):
    pass


class Manager(ServiceProcesses):
    """Serialize operations per service and rediscover real processes on every request."""

    def __init__(self):
        super().__init__(ROOT, STATE)
        self.locks = {key: threading.Lock() for key in SERVICES}
        self._restart_lock = threading.Lock()
        self._restart_batch = None

    def snapshot(self, key, *, processes=None):
        result = super().snapshot(key, processes=processes)
        result['has_subservices'] = key in SERVICE_GROUPS
        return result

    def restart_status(self):
        with self._restart_lock:
            if self._restart_batch is None:
                return None
            return {'id': self._restart_batch['id'], 'active': self._restart_batch['active'],
                    'affected': self._restart_batch['affected'],
                    'services': self._restart_batch['services'].copy()}

    def restart_running(self, targets, *, affected=False, retry=False, automatic_check: Callable[[], bool] | None = None,
                        on_skip: Callable[[dict, str], None] | None = None):
        if not isinstance(targets, list) or not 1 <= len(targets) <= 100:
            raise ValueError('Select one or more running services')
        confirmed = {}
        for target in targets:
            if not isinstance(target, dict):
                raise ValueError('Invalid service identity')
            service, kind, pid, created = (target.get(k) for k in ('id', 'kind', 'pid', 'created'))
            if type(pid) is not int or type(created) not in (int, float):
                raise ValueError('Invalid process identity')
            if isinstance(service, str) and service in SERVICES and kind is None:
                key = service
            elif service is None and kind in ('tensorboard', 'optuna'):
                key = f'{kind}:{pid}'
            else:
                raise ValueError('Invalid service identity')
            if key in confirmed:
                raise ValueError('Duplicate service identity')
            confirmed[key] = {'id': service, 'kind': kind, 'pid': pid, 'created': created}
        with self._restart_lock:
            if self._restart_batch and self._restart_batch['active']:
                raise ValueError('A service restart batch is already running')
            previous = self._restart_batch
            retry_sources = {}
            if retry:
                if previous is None:
                    raise ValueError('No restart batch to retry')
                for key, target in confirmed.items():
                    prior = previous['services'].get(key)
                    if not prior or prior['state'] != 'failed' or any(prior[field] != value for field, value in target.items()):
                        raise ValueError('Retry only failed targets from the previous batch')
                    retry_sources[key] = previous['sources'].get(key)
                affected = previous['affected']
            carry = {}
            if previous and previous['automatic'] and (automatic_check is not None or retry):
                carry = {key: row for key, row in previous['services'].items()
                         if row['state'] == 'failed' and key not in confirmed}
                for key in carry:
                    if key in previous['sources']:
                        retry_sources[key] = previous['sources'][key]
            batch = {'id': secrets.token_hex(12), 'active': True, 'affected': affected, 'sources': retry_sources,
                     'automatic': automatic_check is not None or bool(carry),
                     'services': {**carry, **{key: {**target, 'state': 'pending'} for key, target in confirmed.items()}}}
            self._restart_batch = batch

        def record(key, state, error=''):
            with self._restart_lock:
                batch['services'][key] = {**confirmed[key], 'state': state, 'error': error}

        def skip(key, reason):
            record(key, 'skipped')
            if on_skip is not None:
                on_skip(confirmed[key], reason)

        def run():
            from .archive_control import service_code_changes
            from .service_code import dashboard_code

            try:
                for key in sorted(confirmed, key=lambda item: item == 'experiments'):
                    target = confirmed[key]
                    service, kind, pid, created = (target[k] for k in ('id', 'kind', 'pid', 'created'))
                    try:
                        if service:
                            current = self.snapshot(service)
                            if retry and current['state'] == 'stopped' and not current['pid']:
                                record(key, 'restarting')
                                self.submit(service, 'start', None).join()
                            else:
                                if current['state'] != 'running' or (current['pid'], current['created']) != (pid, created):
                                    skip(key, 'deferred')
                                    continue
                                automatic = automatic_check is not None
                                guard = service_activity(self.state, service) if automatic else nullcontext()
                                try:
                                    with guard:
                                        if automatic_check is not None and (
                                                self.snapshot(service)['state'] != 'running' or not automatic_check()):
                                            skip(key, 'deferred')
                                            continue
                                        if affected and not service_code_changes(
                                                service, started=created, verified_only=automatic):
                                            skip(key, 'checking')
                                            continue
                                        record(key, 'restarting')
                                        if automatic_check is None:
                                            self.submit(service, 'restart', pid, created).join()
                                        else:
                                            self.submit(service, 'restart', pid, created, preflight=automatic_check).join()
                                except (portalocker.exceptions.LockException, _ServiceBusy):
                                    if not automatic:
                                        raise
                                    skip(key, 'busy')
                                    continue
                            current = self.snapshot(service)
                            if (automatic_check is not None and not current['error']
                                    and (current['pid'], current['created']) == (pid, created)):
                                skip(key, 'deferred')
                                continue
                            if current['state'] != 'running' or (current['pid'], current['created']) == (pid, created):
                                raise RuntimeError(current['error'] or 'Service did not become ready')
                        else:
                            instances = DashboardProcesses(self.root, self.state)
                            rows = instances.discover(managed_only=True)
                            row = next((row for row in rows if row['kind'] == kind and row['pid'] == pid
                                        and row['created'] == created and row['status'] == 'running'), None)
                            if row is not None and row['source']:
                                if affected and not dashboard_code(kind, created):
                                    record(key, 'skipped')
                                    continue
                                batch['sources'][key] = row.get('archive_source') or row['source']
                                record(key, 'restarting')
                                instances.act({'action': 'restart', 'kind': kind, 'pid': pid, 'created': created}, guest=True)
                            elif retry and (source := batch['sources'].get(key)):
                                if any(candidate['kind'] == kind and (candidate.get('archive_source') or candidate['source'])
                                       == source for candidate in rows):
                                    record(key, 'skipped')
                                    continue
                                record(key, 'restarting')
                                instances.act({'action': 'start', 'kind': kind, 'source': source}, guest=True)
                            else:
                                record(key, 'skipped')
                                continue
                        record(key, 'restarted')
                    except Exception as exc:
                        record(key, 'failed', str(exc))
            finally:
                with self._restart_lock:
                    batch['active'] = False
                    if automatic_check is not None and all(batch['services'][key]['state'] == 'skipped' for key in confirmed):
                        self._restart_batch = previous

        if automatic_check is None:
            threading.Thread(target=run, daemon=True).start()
            return self.restart_status()

        run()
        # The automatic caller observes only targets from this attempt.
        return {'id': batch['id'], 'active': False, 'affected': affected,
                'services': {key: batch['services'][key] for key in confirmed}}

    def _stop_targets(self, key: str, process: psutil.Process, created: float) -> list[psutil.Process]:
        with suppress(psutil.NoSuchProcess):
            if psutil.Process(process.pid).create_time() != created:
                raise ValueError('Process identity changed')
            return [process] if key in HEALTH_SERVICES else process.children(recursive=True) + [process]
        return []

    def _exit_targets(self, key: str, processes: list[psutil.Process]) -> list[psutil.Process]:
        targets = []
        group = SERVICE_GROUPS.get(key)
        if group is not None:
            for child in group.services:
                targets.extend(self._exit_targets(child, self.discover(child)))
            if group.has_dashboards:
                targets.extend(DashboardProcesses(self.root, self.state).managed_processes())
        for process in processes:
            targets.extend(self._stop_targets(key, process, process.create_time()))
        return targets

    def submit(self, key, action, identity, created=None, *, preflight: Callable[[], bool] | None = None):
        if not isinstance(key, str) or not isinstance(action, str):
            raise ValueError('Invalid service or operation')
        if key not in SERVICES or action not in ('start', 'stop', 'exit', 'restart', 'scan'):
            raise ValueError('Unknown service or operation')
        if action == 'scan' and key != 'storage':
            raise ValueError('Scanning is only available for storage')
        if not self.locks[key].acquire(blocking=False):
            raise _ServiceBusy('An operation is already running')
        self.status[key] = {'start': 'starting', 'stop': 'stopping', 'exit': 'stopping',
                            'restart': 'restarting', 'scan': 'scanning'}[action]
        self.errors[key] = ''
        def work():
            admitted = False
            try:
                from src.ops.monitor_lock import interface_operation

                with interface_operation(self.state, key=key):
                    admitted = True
                    matches = self.discover(key)
                    if action in ('stop', 'exit', 'restart', 'scan'):
                        current = (matches[0].pid, matches[0].create_time()) if matches else (None, None)
                        if current != (identity, created) or (not matches and action != 'exit'):
                            raise ValueError('Service identity changed; refresh and try again')
                    if action == 'exit':
                        stop_processes(list(dict.fromkeys(self._exit_targets(key, matches[:1]))))
                    elif action == 'scan':
                        record = json.loads((self.state / 'storage.json').read_text())
                        with open_loopback(Request(record['control'], data=b'{}', method='POST'), timeout=5):
                            pass
                    else:
                        restart_port = None
                        if action in ('stop', 'restart'):
                            process = matches[0]
                            process_created = process.create_time()
                            if action == 'restart':
                                current = self.snapshot(key)
                                if current['pid'] != identity or current['created'] != created:
                                    raise ValueError('Service identity changed; refresh and try again')
                                restart_port = urlsplit(current.get('url', '')).port
                            if preflight is not None and not preflight():
                                return
                            stop_processes(self._stop_targets(key, process, process_created))
                        if action in ('start', 'restart'):
                            if self.discover(key):
                                raise ValueError('A service instance already exists')
                            self.start(key, port=restart_port)
            except Exception as exc:
                if admitted or preflight is None or not isinstance(exc, ValueError):
                    self.errors[key] = str(exc)
            finally:
                self.status[key] = ''
                self.locks[key].release()
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        return worker
