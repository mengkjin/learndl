"""Conservative, bounded master fast-forward for the short-lived watchdog."""
from __future__ import annotations

__all__ = [
    'GitUpdateError',
    'training_blocker',  # Imported by the immutable 0.8.20 storage recovery patch.
    'check_and_update',
    'main',
]

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from contextlib import ExitStack, contextmanager
from functools import partial

import portalocker

from . import checkout, maintenance_activity, upgrade_notifications
from .checkout import GitUpdateError
from .config import runtime_dir
from .maintenance_activity import training_blocker

from src.ops.console import logger


@contextmanager
def _checkout_leases(store, directory: Path, *, version_upgrade: bool):
    from src.ops.patch_admission import CodeBusy, code_lease
    from . import git_handoff
    from .maintenance_gate import MaintenanceLockBusy, permit

    busy = (MaintenanceLockBusy, CodeBusy)
    with ExitStack() as leases:
        def acquire():
            with ExitStack() as attempt:
                attempt.enter_context(permit(exclusive=True, blocking=False, task_class='git', automatic=True))
                attempt.enter_context(code_lease(directory))
                leases.enter_context(attempt.pop_all())

        try:
            acquire()
        except busy:
            if version_upgrade:
                raise
            with git_handoff.begin(store, directory, partial(maintenance_activity.training_blocker, allow_exited_continuous=True)) as deadline:
                if deadline is None:
                    raise
                while time.monotonic() < deadline:
                    try:
                        acquire()
                    except busy:
                        remaining = deadline - time.monotonic()
                        if remaining > 0:
                            time.sleep(min(.5, remaining))
                    else:
                        break
                else:
                    raise
        yield


def _file_lock_reason(exc: portalocker.LockException) -> str:
    from .maintenance_notice import lock_reason
    path = getattr(exc.fh, 'name', None)
    return lock_reason(Path(path), 'exclusive') if isinstance(path, str) else str(exc)


def check_and_update(options: dict, *, root: Path | None = None) -> dict:
    from src.proj import MACHINE, PATH
    root = root or PATH.main
    from . import channels
    from .task_pause import PAUSE_REASON, paused
    if MACHINE.platform_server and paused(scope='system'):
        return {'status': 'deferred', 'reason': PAUSE_REASON}
    directory = runtime_dir()
    channel_worker = MACHINE.platform_server and channels.enabled()
    if not channel_worker:
        from src.ops.version_patch import advance_empty_ledger
        if advanced := advance_empty_ledger(root, directory.parent):
            return {'status': 'ready', 'version': advanced, 'patches': []}
    if not MACHINE.platform_server:
        return {'status': 'skipped', 'reason': 'server only'}
    directory.mkdir(parents=True, exist_ok=True)
    from .maintenance_gate import MaintenanceBusy, permit
    if channel_worker:
        try:
            return _channel_update(root, options)
        except portalocker.LockException as exc:
            # Contention on the worker lock precedes reading the transaction state.
            from . import priority
            from .autofix_store import Store, state_dir
            pending = priority.read(Store(state_dir()))['phase'] in {'checkout', 'blocked'}
            return dict(status='deferred', reason=_file_lock_reason(exc), verification_lock_busy=pending)
    try:
        with permit(exclusive=True, blocking=False, task_class='git', automatic=True):
            from . import priority
            if priority.enabled():
                from .autofix_store import Store, state_dir
                controls = Store(state_dir())
                current = priority.read(controls)
                if current['phase'] not in {'checkout', 'blocked'}:
                    priority.write(controls, dict(current, phase='draining'))
            with portalocker.Lock(str(directory / 'git_update.lock'), mode='a', timeout=0):
                return _admitted_update(root, options)
    except (portalocker.LockException, MaintenanceBusy):
        return {'status': 'deferred', 'reason': 'execution/code lease occupied; Git retains priority'}


def _admitted_update(root, options, *, target_snapshot=None, migrate=None, ordinary_git: bool = False, full_version=None):
    from . import priority
    if not priority.enabled():
        return _update(root, options)
    from .autofix_store import Store, state_dir
    store = Store(state_dir())
    state = priority.read(store)
    if state['phase'] in {'checkout', 'blocked'} and target_snapshot is None:
        # This is a fresh process after an attempted checkout. Never
        # import/dispatch work from the process that changed the tree.
        deadline = time.monotonic() + options.get('max_seconds', 45)
        try:
            reason = checkout.repository_blocker(root, deadline)
            head = checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
            if reason or head != state.get('target'):
                raise GitUpdateError(reason or 'checkout HEAD differs from the intended target')
            if expected := state.get('full_version'):
                from .experimental_upgrade import verify_checkout
                from src.ops.version_patch import MigrationError
                try:
                    verify_checkout(root, expected)
                except (MigrationError, SyntaxError, ValueError) as exc:
                    raise GitUpdateError(str(exc)) from exc
        except (OSError, GitUpdateError) as exc:
            priority.write(store, dict(state, phase='blocked', reason=str(exc), version_verified=False))
            return {'status': 'blocked', 'reason': str(exc)}
        upgrade_notifications.publish_verified_update(root, state, head)
        result = {'status': 'verified', 'after': head}
        if state.get('full_version'):
            result['full_version'] = state['full_version']
        if migrate is not None:
            # The mail worker can now load the verified checkout even if a
            # migration fails. Business workers still see checkout/blocked.
            state = dict(state, version_verified=True, version_verified_head=head)
            priority.write(store, state)
            migration = migrate()
            if migration['status'] == 'deferred':
                # Release the verified checkout. The next tick rediscovers the
                # outstanding patch from the ledger when training is idle.
                result = migration
            elif migration['status'] != 'ready':
                priority.write(store, dict(state, phase='blocked', reason=migration['reason']))
                return migration
        priority.write(store, {'phase': 'idle', 'last_completed': time.time(), 'verified_head': head})
        return result
    if options.get('enabled') is False:
        priority.write(store, {'phase': 'idle', 'last_completed': time.time()})
        return {'status': 'disabled'}
    try:
        if target_snapshot is None:
            result = _update(root, options)
        else:
            result = _update(root, options, target_snapshot=target_snapshot, ordinary_git=ordinary_git,
                             full_version=full_version)
    except Exception as exc:
        # Even a notice/database error after merge must end this Python process.
        result = {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}',
                  'checkout_attempted': priority.read(store)['phase'] == 'checkout'}
    if not result.get('checkout_attempted') and state['phase'] != 'blocked':
        priority.write(store, {'phase': 'idle', 'last_completed': time.time(), 'result': result})
    return result


def _contract_blocker(root: Path, before: str, target: str) -> str | None:
    from .process_contracts import check_transition

    try:
        check_transition(root, before, target)
    except (ValueError, subprocess.SubprocessError) as exc:
        return str(exc)
    return None


def _installation_summary(root: Path, deadline: float) -> str:
    """Read the new checkout's installation decision while the updater holds admission."""
    unavailable = 'Watchdog installation: check unavailable. Inspect installer plan --diff.'
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not (root / 'src/ops/scheduling/install_check.py').is_file():
        return unavailable
    try:
        completed = subprocess.run([sys.executable, '-B', '-m', 'src.ops.scheduling.install_check', '--summary'],
                                   cwd=root, capture_output=True, text=True, check=True, timeout=remaining)
        summary = completed.stdout.rstrip().splitlines()
        if summary and summary[-1].startswith('Watchdog installation: '):
            return summary[-1]
    except (OSError, subprocess.SubprocessError):
        pass
    return unavailable


def _update(root: Path, options: dict, *, target_snapshot=None, ordinary_git: bool = False, full_version=None) -> dict:
    deadline = time.monotonic() + options.get('max_seconds', 45)
    result: dict = {}
    check_training = partial(maintenance_activity.training_blocker, allow_exited_continuous=True) if ordinary_git else maintenance_activity.training_blocker
    try:
        if reason := checkout.repository_blocker(root, deadline):
            return {'status': 'deferred', 'reason': reason}
        before = checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
        result['before'] = before
        # Fetch only master. Keep the target hash fixed for all subsequent checks
        # instead of reading FETCH_HEAD which another fetch could overwrite.
        if target_snapshot is None:
            checkout.run_git(root, ['fetch', '--no-tags', '--no-recurse-submodules', 'origin',
                        'refs/heads/master:refs/learndl/watchdog-master'], deadline)
            target = checkout.run_git(root, ['rev-parse', 'refs/learndl/watchdog-master^{commit}'], deadline)
        else:
            expected_before, target = target_snapshot
            if before != expected_before:
                return dict(result, status='deferred', reason='HEAD changed since remote check')
        result = {'before': before, 'remote_head': target}
        if before == target:
            return dict(result, status='up_to_date')
        # Empty output signals merge-base exit 1; asking for the actual base also
        # distinguishes local-ahead/diverged histories without changing them.
        base = checkout.run_git(root, ['merge-base', before, target], deadline, allow_failure=True)
        if base != before:
            return dict(result, status='deferred', reason='local commits or divergent master; manual review required')
        if reason := check_training():
            return dict(result, status='deferred', reason=reason)
        if target_snapshot is None and (reason := _contract_blocker(root, before, target)):
            return dict(result, status='blocked', reason=reason)
        changed = checkout.run_git(root, ['diff', '--name-only', before, target], deadline).splitlines()
        # Recheck after network access, immediately before replacing any files.
        if reason := checkout.repository_blocker(root, deadline):
            return dict(result, status='deferred', reason=reason)
        if checkout.run_git(root, ['rev-parse', 'HEAD'], deadline) != before:
            return dict(result, status='deferred', reason='local HEAD changed during check')
        if reason := check_training():
            return dict(result, status='deferred', reason=reason)
        if deadline - time.monotonic() < 10:
            return dict(result, status='deferred', reason='insufficient remaining checkout time budget')
        from . import priority
        if priority.enabled():
            from .autofix_store import Store, state_dir
            store = Store(state_dir())
            if target_snapshot is not None and not ordinary_git:
                from . import channels, upgrade_window
                if (checkout.run_git(root, ['rev-parse', 'refs/learndl/watchdog-master^{commit}'], deadline) != target
                        or not upgrade_window.active(channels.request(store, 'git'), time.time())):
                    return dict(result, status='deferred', reason='Git upgrade changed or expired before checkout')
            # Intent precedes the first write to the checkout; crashes remain
            # blocked until a new process verifies the exact intended commit.
            priority.write(store, dict(priority.read(store), phase='checkout', target=target, before=before,
                                       version_verified=False, ordinary_git=ordinary_git, full_version=full_version))
        if full_version:
            result['full_version'] = full_version
        result['checkout_attempted'] = True
        checkout.run_git(root, ['-c', 'merge.autostash=false', 'merge', '--ff-only', '--no-edit', '--no-overwrite-ignore', target], deadline)
        after = checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
        if after != target:
            raise GitUpdateError('HEAD changed unexpectedly during automatic update')
        follow_up = []
        if any(path in {'pyproject.toml', 'uv.lock', '.python-version'} or path.startswith('requirements') for path in changed):
            follow_up.append('dependency/runtime files changed; environment synchronization may be required')
        follow_up.append(_installation_summary(root, deadline))
        if any(path in {'configs/automation/autofix.yaml', 'runs/autofix/tasks.yaml'} or path.startswith('scripts/.autofix/') for path in changed):
            follow_up.append('autofix definitions changed; the separate worker validates new enabled IDs; '
                             'this Git notification does not confirm Autofix startup or completion')
        result.update(status='updated', after=after, changed_files=changed, follow_up=follow_up)
        result['notification_id'] = upgrade_notifications.queue_update_email(result, root)
        return result
    except (OSError, GitUpdateError) as exc:
        # Returning an error result still advances the five-minute poll deadline;
        # authentication/network failures must not cause a one-minute retry storm.
        return dict(result, status='error', reason=str(exc))


def _automatic_patch_retry(root, runtime, deadline, head=None):
    """Select a failed patch only once per clean fast-forward commit."""
    from src.ops import patch_ledger

    snapshot = patch_ledger.status(root, runtime)
    failed = snapshot['failed']
    if failed is None:
        return None
    head = head or checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
    if any(row['patch'] == failed['patch'] and row['commit_hash'] == head for row in snapshot['records']):
        return None
    if checkout.repository_blocker(root, deadline):
        return None
    previous = failed['commit_hash']
    if checkout.run_git(root, ['merge-base', previous, head], deadline, allow_failure=True) == previous:
        return failed['patch']
    return None


def _failed_patch_for_remote_check(root, runtime, state, deadline):
    """A verified failed attempt at HEAD can look for a fix before execution admission."""
    from src.ops import patch_ledger
    from src.ops.patch_diagnostics import failure_summary

    try:
        snapshot = patch_ledger.status(root, runtime)
    except (patch_ledger.MigrationError, OSError, sqlite3.Error, ValueError, SyntaxError):
        return None  # The normal reconciliation path owns invalid or missing ledgers.
    failed = snapshot['failed']
    if not failed or failed['status'] not in {'failed', 'interrupted'}:
        return None
    head = checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
    if state['phase'] in {'checkout', 'blocked'} and (
            not state.get('version_verified') or state.get('version_verified_head') != head
            or state['target'] != head):
        return None
    if failed['commit_hash'] != head:
        return None  # Retry a new local revision through exclusive reconciliation first.
    try:
        upgrade_notifications.queue_version_failure(failed)
    except Exception as exc:
        logger.error('Could not queue version patch email: %s', exc)
    summary = failure_summary(failed)
    return {'status': 'blocked', 'reason': f'{failed["patch"]} requires a repair: {summary["error"]}',
            'failure': summary, 'log': failed['log_path'], 'attempt_id': failed['id']}


def _channel_update(root, options, *, verify_only=False):
    """Reconcile data and check for a fast-forward or a repair for a failed patch."""
    from . import channels, priority, remote_upgrade, experimental_upgrade, upgrade_window
    from .worker_bootstrap import pending_install_git_check
    from .autofix_store import Store, state_dir
    from .maintenance_gate import permit, MaintenanceBusy, MaintenanceLockBusy, pass_fds
    from .training_maintenance import publish_request
    from .config import installed_config
    from src.ops import patch_admission, version_patch as version
    from src.ops import upgrade_requests
    from src.ops.patch_services import PatchServices
    from src.shared.file_ops import atomic_json

    directory = runtime_dir()
    runtime = directory.parent
    interval = options.get('interval_seconds', 60)
    result = {}
    keep_reservation = False
    confirmed_patch = False
    confirmed_git = False
    with portalocker.Lock(str(directory / 'git-worker.lock'), timeout=0):
        # Discovery reads Git objects and the patch ledger snapshot without using
        # the scheduler's business locks or requiring a clean checkout.
        target = None
        fetch_error = None
        if options.get('enabled') and not verify_only:
            deadline = time.monotonic() + options.get('max_seconds', 45)
            try:
                checkout.run_git(root, ['fetch', '--no-tags', '--no-recurse-submodules', '--no-write-fetch-head',
                            '--no-auto-gc', '--refmap=', 'origin',
                            '+refs/heads/master:refs/learndl/watchdog-master'], deadline)
                target = checkout.run_git(root, ['rev-parse', 'refs/learndl/watchdog-master^{commit}'], deadline)
            except (OSError, GitUpdateError) as exc:
                fetch_error = exc
            source = manifest = None
            if target:
                try:
                    source = checkout.run_git(root, ['show', f'{target}:{version.VERSION_FILE}'], deadline)
                    manifest = experimental_upgrade.manifest_at(lambda args: checkout.run_git(root, args, deadline), target)
                except (OSError, GitUpdateError):
                    source = None  # Preview metadata is not used to authorize checkout.
            remote_upgrade.record(root, directory, target, source, manifest)

        store = Store(state_dir())
        state = priority.read(store)
        checkout_pending = state['phase'] in {'checkout', 'blocked'}
        if verify_only and not checkout_pending:
            return {'status': 'skipped', 'reason': 'no pending checkout'}
        installation_id = pending_install_git_check(store.directory)
        checked_repository = False
        try:
            activated = patch_admission.activation(installed_config())
            retry_enabled = activated and bool(options.get('enabled')) and options.get('retry_failed_patch_on_update', True)
            requested = upgrade_requests.pending(root, directory, 'watchdog') if activated else None
            if not checkout_pending:
                advanced = version.advance_empty_ledger(root, runtime, confirm_current=bool(requested))
                if advanced:
                    upgrade_requests.finish_ledger_request(root, directory, requested, advanced)
                    result = {'status': 'ready', 'version': advanced, 'patches': []}
                    return result
            needs_reconciliation = checkout_pending or bool(requested) or (
                activated and (patch_admission.needs_migration(root, runtime) or PatchServices(root, runtime).reconcile_needed()))

            def migrate(fd):
                if reason := maintenance_activity.training_blocker(allow_exited_continuous=checkout_pending and state.get('ordinary_git') is True):
                    return {'status': 'deferred', 'reason': reason}
                try:
                    def apply(retry):
                        return version.apply_pending(root, runtime, pass_fds=(fd, *pass_fds()),
                                                     notify=upgrade_notifications.queue_version_failure, retry=retry)

                    if outcome := upgrade_requests.run_requested(root, directory, 'watchdog', apply):
                        return outcome
                    deadline = time.monotonic() + options.get('max_seconds', 45)
                    retry = None
                    # An empty ledger can still initialize through apply_pending.
                    if retry_enabled and version.ledger_path(runtime).is_file():
                        retry = _automatic_patch_retry(root, runtime, deadline)
                    return apply(retry)
                except Exception as exc:
                    return {'status': 'blocked', 'reason': f'{type(exc).__name__}: {exc}'}

            if needs_reconciliation:
                if activated and not checkout_pending:
                    try:
                        migration = version.status(root, runtime)
                        if migration['baseline'] and migration['pending'] and not migration['failed']:
                            version.committed_catalog(root, 'HEAD', migration['target'])
                            publish_request('patch', migration['target'], directory=directory, interval=interval)
                            confirmed_patch = True
                    except (version.MigrationError, OSError, sqlite3.Error, SyntaxError, ValueError, subprocess.SubprocessError):
                        # The regular migration path reports invalid or unreadable state.
                        pass
                def repair_check():
                    if retry_enabled:
                        return _failed_patch_for_remote_check(
                            root, runtime, priority.read(store), time.monotonic() + options.get('max_seconds', 45))
                    return None

                try:
                    with permit(exclusive=True, blocking=False, task_class='git', automatic=True), version.code_lease(directory) as fd:
                        if checkout_pending:
                            if (retry_enabled or requested) and state.get('version_verified_head') == state.get('target'):
                                deadline = time.monotonic() + options.get('max_seconds', 45)
                                head = checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
                                if head != state['target']:
                                    retry = requested['patch'] if requested and requested['head'] == head else None
                                    if not retry and retry_enabled:
                                        retry = _automatic_patch_retry(root, runtime, deadline, head)
                                    if retry:
                                        version.verify_manual_checkout(root, runtime, retry=retry)
                            result = _admitted_update(root, options, migrate=(lambda: migrate(fd)) if activated else None)
                        else:
                            result = migrate(fd)
                except (portalocker.LockException, MaintenanceBusy, version.CodeBusy):
                    if not (repair := repair_check()):
                        raise
                    result = repair
                if result.get('status') == 'deferred':
                    result = repair_check() or result
                state = priority.read(store)
                if (verify_only or not retry_enabled or result.get('status') != 'blocked' or not result.get('attempt_id')
                        or (checkout_pending and not state.get('version_verified'))):
                    return result

            if not options.get('enabled'):
                result = {'status': 'disabled'}
                return result
            checked_repository = True
            deadline = time.monotonic() + options.get('max_seconds', 45)
            if reason := checkout.repository_blocker(root, deadline):
                result = dict(result, git_update={'status': 'deferred', 'reason': reason}) if result else {
                    'status': 'deferred', 'reason': reason}
                return result
            if fetch_error is not None:
                raise fetch_error
            if target is None:
                raise GitUpdateError('No upstream commit was fetched')
            before = checkout.run_git(root, ['rev-parse', 'HEAD'], deadline)
            if target == before:
                upgrade_window.target_changed(store)
                result = result or {'status': 'up_to_date'}
                return result
            if checkout.run_git(root, ['merge-base', before, target], deadline, allow_failure=True) != before:
                result = {'status': 'deferred', 'reason': 'local commits or divergent master'}
                return result
            if reason := _contract_blocker(root, before, target):
                result = dict(result, status='blocked', reason=reason)
                return result
            if result.get('attempt_id'):
                result['repair_head'] = target
            try:
                change = experimental_upgrade.classify(lambda args: checkout.run_git(root, args, deadline), before, target)
            except (ValueError, SyntaxError, version.MigrationError) as exc:
                result = dict(result, status='blocked', reason=str(exc))
                return result
            confirmed_git = change.kind != 'ordinary'

            def unchanged():
                return (checkout.run_git(root, ['rev-parse', 'HEAD'], deadline) == before
                        and checkout.run_git(root, ['rev-parse', 'refs/learndl/watchdog-master^{commit}'], deadline) == target)

            if confirmed_git:
                reason = upgrade_window.reserve(store, directory, before, target, change.kind, interval, unchanged)
            else:
                publish_request('git', directory=directory)
                upgrade_window.target_changed(store)
                reason = None if channels.reserve(store, 'git', channels.GROUPS, version_upgrade=False) else (
                    'maintenance occupied or cooling down')
            keep_reservation = True
            if reason:
                result = dict(result, status='deferred', reason=reason)
                return result
            check_training = (maintenance_activity.training_blocker if confirmed_git else
                              partial(maintenance_activity.training_blocker, allow_exited_continuous=True))
            with _checkout_leases(store, directory, version_upgrade=confirmed_git):
                if reason := check_training():
                    result = dict(result, status='deferred', reason=reason)
                    return result
                # The exclusive leases already prevent admission. Keep a bounded
                # waiting record until checkout intent is durable, even on SIGKILL.
                if not confirmed_git:
                    channels.running(store, 'git')
                result = _admitted_update(root, options, target_snapshot=(before, target), ordinary_git=not confirmed_git,
                                          full_version=change.full_version)
                result['upgrade_kind'] = change.kind
                keep_reservation = False
                return result
        except (portalocker.LockException, MaintenanceBusy, version.CodeBusy) as exc:
            from .maintenance_notice import lock_reason, record_failure
            reason = str(exc) or 'maintenance access unavailable'
            if isinstance(exc, version.CodeBusy):
                reason = lock_reason(directory / 'git_update.lock', 'exclusive')
            elif isinstance(exc, portalocker.LockException):
                reason = _file_lock_reason(exc)
            record_failure(store, 'git', reason)
            result = dict(result, status='deferred', reason=reason)
            if checkout_pending and isinstance(exc, (MaintenanceLockBusy, version.CodeBusy, portalocker.LockException)):
                result = dict(result, verification_lock_busy=True)
            return result
        except (OSError, GitUpdateError, version.MigrationError) as exc:
            result = dict(result, status='error', reason=str(exc))
            return result
        finally:
            if not (confirmed_patch and result.get('status') == 'deferred'):
                publish_request('patch', directory=directory)
            if not (result.get('checkout_attempted') or
                    (keep_reservation and confirmed_git and result.get('status') == 'deferred')):
                publish_request('git', directory=directory)
            if (not keep_reservation and not result.get('checkout_attempted')
                    and priority.read(store)['phase'] not in {'checkout', 'blocked'}):
                if (result.get('status') not in {'deferred', 'error', 'blocked'}
                        or not upgrade_window.withdraw(store, str(result.get('reason', 'Git upgrade interrupted')))):
                    channels.release(store, 'git')
            if window := channels.request(store, 'git').get('window'):
                result['upgrade_window'] = window
            if installation_id:
                result['post_install_request_id'] = installation_id
                if result.get('status') == 'disabled' or (checked_repository and not keep_reservation):
                    channels.finish_install_git_check(store, installation_id)
            atomic_json(directory / 'git-channel.json', dict(result, checked_at=time.time()))


def _verify_local_checkout(options, *, retry_seconds: float = 5.0) -> dict:
    from src.proj import PATH

    deadline = time.monotonic() + retry_seconds
    while True:
        try:
            result = _channel_update(PATH.main, options, verify_only=True)
        except portalocker.LockException as exc:
            # git-worker.lock is taken outside the reconciliation transaction.
            result = dict(status='deferred', reason=_file_lock_reason(exc), verification_lock_busy=True)
        if not result.get('verification_lock_busy'):
            return result
        logger.warning('Git checkout verification deferred: %s', result['reason'], extra={'console_stderr': True})
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return result
        time.sleep(min(.5, remaining))


def main(*, verify_only=False):
    from .config import installed_config
    from . import channels
    from src.shared.file_ops import atomic_json
    config = installed_config() or {}
    if not channels.enabled():
        return 0
    from .task_pause import paused
    if paused(scope='system'):
        return 0
    options = config['watchdog']['jobs'].get('git_auto_update', {})
    try:
        if verify_only:
            result = _verify_local_checkout(options)
        else:
            from .install_check import check
            try:
                check()
            except Exception as exc:
                logger.error('Could not reconcile installation requirements: %s', exc)
            result = check_and_update(options)
            if result.get('verification_lock_busy'):
                logger.warning('Git checkout verification deferred: %s', result['reason'], extra={'console_stderr': True})
                result = _verify_local_checkout(options)
    except Exception as exc:
        result = {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}
    # On checkout, do not import project modules after the tree changed.
    atomic_json(runtime_dir() / 'git-channel.json', dict(result, checked_at=time.time()))
    logger.info(json.dumps(result, ensure_ascii=False))
    if not verify_only and result.get('checkout_attempted'):
        # All worker, maintenance and code leases have been released. Load the
        # checked-out candidate in a new interpreter, even if the merge reported an error.
        verified = subprocess.run([sys.executable, '-m', 'src.ops.scheduling.git_update',
                                   '--verify-checkout'], close_fds=True)
        return verified.returncode or int(result.get('status') == 'error')
    return int(result.get('status') in {'error', 'blocked'})


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--verify-checkout']):
        raise SystemExit('Usage: python -m src.ops.scheduling.git_update [--verify-checkout]')
    raise SystemExit(main(verify_only=bool(sys.argv[1:])))
