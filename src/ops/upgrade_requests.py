"""Host-local authorization and progress for Monitor data upgrades."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import time
from typing import NotRequired, TypedDict

import portalocker

from src.ops import patch_admission, patch_ledger
from src.shared.file_ops import atomic_json

__all__ = ['ACTIVE', 'waiting', 'read', 'execution_mode', 'watchdog_blocker', 'preview', 'submit',
           'pending', 'run_requested', 'desktop_tick', 'finish_ledger_request', 'cancel_automatic']

ACTIVE = {'queued', 'running'}


class _UpgradePreview(TypedDict):
    host: str
    mode: str
    applied: str
    target: str
    remaining: int
    head: str
    patch: str | None
    log: str | None
    reason: str | None
    request: NotRequired[dict]
    blocker: NotRequired[str | None]
    action: NotRequired[str]
    id: NotRequired[str]
    attempt: NotRequired[str | None]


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
    return patch_ledger.git(root, 'rev-parse', 'HEAD').decode().strip()


def execution_mode():
    from src.ops.scheduling.config import installed_config
    from src.proj import MACHINE

    if MACHINE.platform_server:
        return 'watchdog'
    return 'unsupported' if installed_config() else 'desktop'


def _read_for_mode(directory, mode):
    """Reconcile queued authorizations under the request lock. A running owner keeps its request."""
    row = read(directory)
    if row.get('phase') == 'queued' and row.get('mode') != mode:
        return _save(directory, row, 'cancelled', 'execution_mode_changed')
    return row


def watchdog_blocker(directory):
    from src.ops.scheduling.config import installed_config

    config = installed_config() or {}
    if config.get('scheduler_version', 1) < 3 or not patch_admission.activation(config):
        return 'watchdog_not_configured'
    interval = config.get('watchdog', {}).get('jobs', {}).get('git_auto_update', {}).get('interval_seconds', 60)
    channel = read(directory, 'git-channel.json')
    if time.time() - channel.get('checked_at', 0) > max(180, interval * 3):
        return 'watchdog_stale'
    return None


def _preview(root, directory, current, mode):
    status = patch_ledger.status(root, directory.parent)
    head = _revision(root)
    failure = status['failed']
    result = _UpgradePreview(
        host=socket.gethostname(), mode=mode, applied=status['applied'], target=status['target'],
        remaining=len(status['pending']), head=head, patch=failure['patch'] if failure else None,
        log=failure['log_path'] if failure else None, reason=failure['error'] if failure else None,
    )
    same_head = current.get('head') == head
    if same_head and current.get('phase') in ACTIVE and not status['ready']:
        result['request'] = current
        result['blocker'] = watchdog_blocker(directory) if mode == 'watchdog' and current['phase'] == 'queued' else None
        return result
    if status['ready'] or not status['baseline'] or (failure and failure['status'] == 'running'):
        return result
    if mode == 'unsupported':
        result['blocker'] = 'watchdog_host_unsupported'
        return result
    if mode == 'watchdog' and (blocker := watchdog_blocker(directory)):
        result['blocker'] = blocker
        return result
    action = 'retry' if failure else 'upgrade'
    identity = dict(head=head, target=status['target'], mode=mode, action=action, attempt=failure['id'] if failure else None,
                    previous=current.get('id') if same_head else None)
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    result.update(action=action, id=identifier, attempt=failure['id'] if failure else None)
    return result


def preview(root, directory):
    with _lock(directory):
        mode = execution_mode()
        return _preview(root, directory, _read_for_mode(directory, mode), mode)


def submit(root, directory, identifier, *, automatic_head: str | None = None):
    if not isinstance(identifier, str) or len(identifier) != 64:
        raise ValueError('Invalid upgrade confirmation')
    with _lock(directory):
        mode = execution_mode()
        current = _read_for_mode(directory, mode)
        if current.get('id') == identifier and current.get('reason') != 'execution_mode_changed':
            return current
        offered = _preview(root, directory, current, mode)
        if offered.get('id') != identifier or 'action' not in offered:
            raise ValueError('The upgrade plan changed. Open the warning and review it again.')
        if automatic_head is not None and (
                mode != 'desktop' or offered['action'] != 'upgrade' or offered['head'] != automatic_head
                or (current.get('head') == automatic_head and current.get('phase') == 'failed')):
            raise ValueError('This upgrade requires manual review')
        patch_ledger.committed_catalog(root, offered['head'], offered['target'])
        row: dict[str, str | bool | None] = dict(id=identifier, head=offered['head'], target=offered['target'], mode=offered['mode'],
                   action=offered['action'], attempt=offered.get('attempt'), patch=offered['patch'])
        if automatic_head is not None:
            row['automatic'] = True
        return _save(directory, row, 'queued')


def cancel_automatic(directory):
    with _lock(directory):
        row = read(directory)
        if row.get('automatic') and row.get('phase') == 'queued':
            _save(directory, row, 'cancelled', 'automatic_upgrade_disabled')


def waiting(directory, row, reason):
    with _lock(directory):
        if read(directory) == row and row['phase'] == 'queued' and row.get('reason') != reason:
            _save(directory, row, 'queued', reason)


def pending(root, directory, mode):
    row = read(directory)
    if row.get('phase') == 'queued' and row.get('mode') != execution_mode():
        with _lock(directory):
            _read_for_mode(directory, execution_mode())
        return None
    if row.get('mode') != mode or row.get('phase') not in ACTIVE:
        return None
    if row['phase'] == 'queued' and _revision(root) != row['head']:
        with _lock(directory):
            if read(directory) == row:
                _save(directory, row, 'cancelled', 'checkout_changed')
        return None
    return row


def run_requested(root, directory, mode, execute, *, automatic_check=None):
    """Run or reconcile one approved request while holding both execution leases."""
    if not read(directory):
        return None
    with _lock(directory):
        row = _read_for_mode(directory, execution_mode())
        if row.get('phase') not in ACTIVE or row.get('mode') != mode:
            return None
        if row.get('automatic') and (automatic_check is None or not automatic_check(row['head'])):
            return None
        if _revision(root) != row['head']:
            _save(directory, row, 'cancelled', 'checkout_changed')
            return None
        status = patch_ledger.status(root, directory.parent)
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
        if row.get('automatic') and (automatic_check is None or not automatic_check(row['head'])):
            return None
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


def finish_ledger_request(root, directory, row, target):
    """Acknowledge a queued approval only for the checkout just reconciled."""
    if row:
        with _lock(directory):
            current = read(directory)
            if (current.get('id') == row['id'] and current.get('phase') in ACTIVE
                    and current.get('target') == target and current.get('head') == _revision(root)):
                _save(directory, current, 'success')


def desktop_tick(root, directory, *, automatic_check=None):
    from src.ops.scheduling.maintenance_gate import MaintenanceBusy, pass_fds, permit
    from src.ops import version_patch as version
    from src.ops.scheduling.maintenance_activity import training_blocker
    from src.ops.scheduling.upgrade_notifications import queue_version_failure

    row = pending(root, directory, 'desktop')
    if row and row.get('automatic'):
        if row['phase'] == 'running':
            failure = None
            try:
                with permit(exclusive=True, blocking=False, task_class='git'), version.code_lease(directory):
                    with _lock(directory):
                        if read(directory) != row:
                            return
                        if _revision(root) != row['head']:
                            _save(directory, row, 'cancelled', 'checkout_changed')
                            return
                        failure = version.reconcile_interrupted(root, directory.parent)
                        if failure:
                            _save(directory, row, 'failed', failure['error'] or failure['status'])
                        elif version.status(root, directory.parent)['ready']:
                            _save(directory, row, 'success')
                        elif automatic_check is None or not automatic_check(row['head']):
                            _save(directory, row, 'cancelled', 'automatic_upgrade_deferred')
                        else:
                            _save(directory, row, 'queued')
            except (MaintenanceBusy, version.CodeBusy, portalocker.LockException):
                return
            if failure and failure['status'] == 'interrupted':
                queue_version_failure(failure)
            return
        if automatic_check is None or not automatic_check(row['head']):
            return
    advanced = version.advance_empty_ledger(root, directory.parent, confirm_current=bool(row),
                                           **({'expected_head': row['head']} if row and row.get('automatic') else {}))
    if advanced:
        finish_ledger_request(root, directory, row, advanced)
        return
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
                run_requested(root, directory, 'desktop', lambda retry: execute(fd, retry),
                              automatic_check=automatic_check)
    except (MaintenanceBusy, version.CodeBusy, portalocker.LockException) as exc:
        waiting(directory, row, str(exc) or 'Maintenance or code lease occupied')
