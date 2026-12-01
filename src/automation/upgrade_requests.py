"""Host-local authorization and progress for Monitor data upgrades."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import time

import portalocker

from src.automation import version_patch as version
from src.shared.file_ops import atomic_json

ACTIVE = {'queued', 'running'}


def read(directory: Path, name='monitor-upgrade.json') -> dict:
    try:
        return json.loads((directory / name).read_text())
    except FileNotFoundError:
        return {}


def _lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    return portalocker.Lock(str(directory / 'monitor-upgrade.lock'), timeout=2)


def _save(directory, row, phase, reason=''):
    row = dict(row, phase=phase, reason=reason, updated_at=time.time())
    atomic_json(directory / 'monitor-upgrade.json', row)
    return row


def _revision(root):
    return version.git(root, 'rev-parse', 'HEAD').decode().strip()


def execution_mode():
    from src.automation.scheduling.config import installed_config
    from src.proj import MACHINE

    return 'watchdog' if MACHINE.platform_server or installed_config() else 'desktop'


def watchdog_blocker(directory):
    from src.automation.scheduling.config import installed_config

    config = installed_config() or {}
    if config.get('scheduler_version', 1) < 3 or not version.activation(config):
        return 'watchdog_not_configured'
    interval = config.get('watchdog', {}).get('jobs', {}).get('git_auto_update', {}).get('interval_seconds', 60)
    channel = read(directory, 'git-channel.json')
    if time.time() - channel.get('checked_at', 0) > max(180, interval * 3):
        return 'watchdog_stale'
    return None


def _preview(root, directory, current, mode):
    status = version.status(root, directory.parent)
    head = _revision(root)
    failure = status['failed']
    result = dict(host=socket.gethostname(), mode=mode, applied=status['applied'],
                  target=status['target'], remaining=len(status['pending']), head=head,
                  patch=failure['patch'] if failure else None,
                  log=failure['log_path'] if failure else None, reason=failure['error'] if failure else None)
    same_head = current.get('head') == head
    if same_head and current.get('phase') in ACTIVE and not status['ready']:
        return dict(result, request=current,
                    blocker=watchdog_blocker(directory) if mode == 'watchdog' and current['phase'] == 'queued' else None)
    if status['ready'] or not status['baseline'] or (failure and failure['status'] == 'running'):
        return result
    if mode == 'watchdog' and (blocker := watchdog_blocker(directory)):
        return dict(result, blocker=blocker)
    action = 'retry' if failure else 'upgrade'
    identity = dict(head=head, target=status['target'], action=action, attempt=failure['id'] if failure else None,
                    previous=current.get('id') if same_head else None)
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(result, action=action, id=identifier, attempt=identity['attempt'])


def preview(root, directory):
    with _lock(directory):
        return _preview(root, directory, read(directory), execution_mode())


def submit(root, directory, identifier):
    if not isinstance(identifier, str) or len(identifier) != 64:
        raise ValueError('Invalid upgrade confirmation')
    with _lock(directory):
        current = read(directory)
        if current.get('id') == identifier:
            return current
        offered = _preview(root, directory, current, execution_mode())
        if offered.get('id') != identifier:
            raise ValueError('The upgrade plan changed. Open the warning and review it again.')
        version.committed_catalog(root, offered['head'], offered['target'])
        row = {key: offered[key] for key in ('id', 'head', 'target', 'mode', 'action', 'attempt', 'patch')}
        return _save(directory, row, 'queued')


def waiting(directory, row, reason):
    with _lock(directory):
        if read(directory) == row and row['phase'] == 'queued' and row.get('reason') != reason:
            _save(directory, row, 'queued', reason)


def pending(root, directory, mode):
    row = read(directory)
    if row.get('mode') != mode or row.get('phase') not in ACTIVE:
        return None
    if row['phase'] == 'queued' and _revision(root) != row['head']:
        with _lock(directory):
            if read(directory) == row:
                _save(directory, row, 'cancelled', 'checkout_changed')
        return None
    return row


def run_requested(root, directory, mode, execute):
    """Run or reconcile one approved request while holding both execution leases."""
    if not read(directory):
        return None
    with _lock(directory):
        row = read(directory)
        if row.get('phase') not in ACTIVE or row.get('mode') != mode:
            return None
        if _revision(root) != row['head']:
            _save(directory, row, 'cancelled', 'checkout_changed')
            return None
        status = version.status(root, directory.parent)
        if status['ready']:
            _save(directory, row, 'success')
            return {'status': 'ready', 'version': status['target'], 'patches': []}
        failure = status['failed']
        if status['target'] != row['target'] or not status['baseline']:
            _save(directory, row, 'cancelled', 'checkout_changed')
            return None
        if failure and failure['id'] != row['attempt'] and failure['status'] != 'running':
            _save(directory, row, 'failed', failure['error'] or failure['status'])
            return None
        if row['attempt'] and not failure and row['phase'] == 'queued':
            _save(directory, row, 'cancelled', 'patch_changed')
            return None
        # A running attempt with an exclusive lease available needs ledger
        # reconciliation. The existing runner marks it interrupted and blocks.
        retry = row['patch'] if failure and failure['id'] == row['attempt'] and failure['status'] != 'running' else None
        row = _save(directory, row, 'running')
    try:
        result = execute(retry)
    except Exception as exc:
        result = {'status': 'blocked', 'reason': str(exc)}
    phase = {'ready': 'success', 'deferred': 'queued'}.get(result['status'], 'failed')
    with _lock(directory):
        if read(directory).get('id') == row['id']:
            _save(directory, row, phase, result.get('reason', ''))
    return result


def desktop_tick(root, directory):
    from src.automation.scheduling.maintenance_gate import MaintenanceBusy, pass_fds, permit
    from src.automation.scheduling.git_update import queue_version_failure, training_blocker

    row = pending(root, directory, 'desktop')
    if not row or execution_mode() != 'desktop':
        return

    def execute(fd, retry):
        return version.apply_pending(root, directory.parent, pass_fds=(fd, *pass_fds()),
                                     notify=queue_version_failure, retry=retry)

    try:
        with permit(exclusive=True, blocking=False, task_class='git'), version.code_lease(directory) as fd:
            reason = training_blocker()
            if reason:
                waiting(directory, row, reason)
            else:
                run_requested(root, directory, 'desktop', lambda retry: execute(fd, retry))
    except (MaintenanceBusy, version.CodeBusy, portalocker.LockException) as exc:
        waiting(directory, row, str(exc) or 'Maintenance or code lease occupied')
