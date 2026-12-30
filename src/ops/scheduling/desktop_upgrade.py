"""Apply desktop-only, opt-in upgrades in a fresh process per checkout."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sqlite3
import subprocess
import time

import portalocker

from src.ops import upgrade_requests as requests, patch_ledger as version
from src.ops.patch_admission import CodeBusy, code_lease
from src.ops.scheduling.git_block_notice import MARKERS
from src.ops.scheduling import checkout, maintenance_activity
from src.ops.scheduling.checkout import GitUpdateError, clean_head
from src.ops.scheduling.desktop_status import DESKTOP_PROGRESS, FETCH_INTERVAL, read_progress
from src.ops.scheduling.maintenance_gate import MaintenanceBusy, permit
from src.ops.scheduling.process_contracts import check_transition
from src.shared.file_ops import atomic_json

__all__ = ['tick']


def _active_git(root: Path, deadline: float) -> bool:
    paths = checkout.run_git(root, ['rev-parse', '--path-format=absolute',
                       *(arg for name in MARKERS for arg in ('--git-path', name))], deadline)
    return any(Path(path).exists() for path in paths.splitlines() if path)


def _upstream(root: Path, deadline: float) -> tuple[str, str, str, str]:
    branch = checkout.run_git(root, ['symbolic-ref', '--quiet', 'HEAD'], deadline, allow_failure=True)
    upstream = checkout.run_git(root, ['for-each-ref', '--format=%(upstream:remotename)%09%(upstream:remoteref)%09%(upstream)',
                           '--', branch], deadline) if branch else ''
    fields = upstream.split('\t')
    if (len(fields) != 3 or fields[0] in ('', '.') or not fields[1].startswith('refs/heads/')
            or not fields[2].startswith('refs/remotes/')):
        raise ValueError('The checked-out branch needs a remote upstream')
    return branch, fields[0], fields[1], fields[2]


def tick(root: Path, directory: Path, head: str, *, enabled: Callable[[], bool]) -> None:
    if requests.execution_mode() != 'desktop':
        return
    progress = read_progress(directory)
    checked_at = progress.get('checked_at', 0)
    pending_head = progress.get('pending_head')

    def record(phase, reason='', **fields):
        atomic_json(directory / DESKTOP_PROGRESS, dict(fields, phase=phase, reason=reason, head=head,
                                                pending_head=pending_head, checked_at=checked_at, updated_at=time.time()))

    def allowed(expected) -> bool:
        return enabled() and clean_head(root) == expected

    try:
        directory.mkdir(parents=True, exist_ok=True)
        with portalocker.Lock(directory / 'git-worker.lock', timeout=0, fail_when_locked=True):
            if clean_head(root) != head:
                return
            if progress.get('phase') == 'checkout':
                if head not in (progress['head'], progress['before']):
                    current = version.status(root, directory.parent, required=False)
                    if not current['ready']:
                        return  # An operator has switched revisions. Verify that checkout manually.
                elif head == progress['head']:
                    version.committed_catalog(root, head, version.code_version(root))
                    pending_head = head
                if head == progress['before']:
                    record('error', progress.get('reason') or 'Fast-forward did not complete')
                else:
                    record('waiting' if enabled() else 'disabled')
            if not allowed(head):
                return
            if _active_git(root, time.monotonic() + 5):
                record('waiting', 'Another Git operation is in progress')
                return

            current = version.status(root, directory.parent, required=False)
            request = requests.read(directory)
            if request.get('head') == head and request.get('phase') == 'running':
                requests.desktop_tick(root, directory, automatic_check=allowed)
                return
            failure = current['failed']
            if failure is not None or (request.get('head') == head and request.get('phase') == 'failed'
                                       and not current['ready']):
                reason = ((failure['error'] or failure['status']) if failure else request.get('reason'))
                record('blocked', reason or 'A version patch needs manual review or retry',
                       patch_log=failure['log_path'] if failure else None)
                return
            if current['baseline'] is None:
                record('blocked', 'The data version ledger needs initialization')
                return
            if not current['ready']:
                if request.get('phase') not in requests.ACTIVE and current['pending']:
                    offered = requests.preview(root, directory)
                    if offered.get('action') == 'upgrade' and (identifier := offered.get('id')) and allowed(head):
                        requests.submit(root, directory, identifier, automatic_head=head)
                record('waiting', 'Waiting for version patches to complete')
                requests.desktop_tick(root, directory, automatic_check=allowed)
                return

            if request.get('phase') in requests.ACTIVE:
                requests.desktop_tick(root, directory, automatic_check=allowed)
                return
            pending_head = None
            if time.time() - checked_at < FETCH_INTERVAL:
                if read_progress(directory).get('phase') not in ('deferred', 'error'):
                    record('ready')
                return
            checked_at = time.time()
            record('ready')
            deadline = time.monotonic() + 45
            branch = _upstream(root, deadline)
            _, remote, ref, tracking = branch
            checkout.run_git(root, ['fetch', '--no-tags', '--no-recurse-submodules', '--', remote, f'+{ref}:{tracking}'], deadline)
            target = checkout.run_git(root, ['rev-parse', tracking + '^{commit}'], deadline)
            if target == head:
                return
            if checkout.run_git(root, ['merge-base', head, target], deadline, allow_failure=True) != head:
                record('deferred', 'The local branch is ahead of or has diverged from its upstream')
                return
            check_transition(root, head, target)
            new_version = version.parse_code_version(checkout.run_git(root, ['show', f'{target}:{version.VERSION_FILE}'], deadline))
            version.preview_pending(root, directory.parent, target, new_version)
            with permit(exclusive=True, blocking=False, task_class='git'), code_lease(directory):
                if reason := maintenance_activity.training_blocker():
                    record('deferred', reason)
                    return
                if (not allowed(head) or _active_git(root, deadline) or _upstream(root, deadline) != branch
                        or checkout.run_git(root, ['rev-parse', tracking], deadline) != target
                        or requests.read(directory).get('phase') in requests.ACTIVE):
                    record('deferred', 'The checkout or upgrade request changed during the remote check')
                    return
                atomic_json(directory / DESKTOP_PROGRESS, {
                    'phase': 'checkout', 'head': target, 'before': head, 'checked_at': checked_at,
                    'updated_at': time.time(), 'reason': '',
                })
                if not allowed(head):
                    record('deferred', 'The working tree changed before checkout')
                    return
                checkout.run_git(root, ['-c', 'merge.autostash=false', 'merge', '--ff-only', '--no-edit', '--no-overwrite-ignore',
                            target], deadline)
                # Exit before importing or executing patch code from the new checkout.
    except (MaintenanceBusy, CodeBusy):
        record('deferred', 'Maintenance is in progress')
    except portalocker.exceptions.LockException:
        return
    except (GitUpdateError, OSError, ValueError, sqlite3.Error, SyntaxError,
            version.MigrationError, subprocess.SubprocessError) as exc:
        latest = read_progress(directory)
        if latest.get('phase') == 'checkout':
            # Keep the intended revision until the next invocation reconciles it.
            atomic_json(directory / DESKTOP_PROGRESS, dict(latest, reason=str(exc)))
        else:
            record('error', str(exc))
