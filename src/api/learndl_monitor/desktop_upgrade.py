"""Apply desktop-only, opt-in upgrades in a fresh process per checkout."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import portalocker

from src.automation import upgrade_requests as requests, version_patch as version
from src.automation.scheduling.git_block_notice import MARKERS
from src.automation.scheduling.git_update import GitUpdateError, _git, training_blocker
from src.automation.scheduling.maintenance_gate import MaintenanceBusy, permit
from src.automation.scheduling.process_contracts import check_transition
from src.shared.file_ops import atomic_json

from .checkout import clean_head
from .preferences import Preferences
from .services import SERVICES

__all__ = ['FETCH_INTERVAL', 'read_progress', 'restart_blocked']

FETCH_INTERVAL = 600
_PROGRESS = 'desktop-auto-upgrade.json'


def read_progress(directory: Path) -> dict:
    return requests.read(directory, _PROGRESS)


def _enabled(state: Path) -> bool:
    return Preferences(state, SERVICES).read().get('desktop_auto_upgrade') is True


def restart_blocked(root: Path, directory: Path, state: Path) -> bool:
    """Keep new console workers behind checkout and patch verification."""
    progress = read_progress(directory)
    if progress.get('phase') == 'checkout':
        return True
    if not progress.get('pending_head') and (not _enabled(state) or requests.execution_mode() != 'desktop'):
        return False
    try:
        return not version.status(root, directory.parent, required=False)['ready']
    except (version.MigrationError, OSError, sqlite3.Error, ValueError, SyntaxError):
        return True


def _active_git(root: Path, deadline: float) -> bool:
    paths = _git(root, ['rev-parse', '--path-format=absolute',
                       *(arg for name in MARKERS for arg in ('--git-path', name))], deadline)
    return any(Path(path).exists() for path in paths.splitlines() if path)


def _upstream(root: Path, deadline: float) -> tuple[str, str, str, str]:
    branch = _git(root, ['symbolic-ref', '--quiet', 'HEAD'], deadline, allow_failure=True)
    upstream = _git(root, ['for-each-ref', '--format=%(upstream:remotename)%09%(upstream:remoteref)%09%(upstream)',
                           '--', branch], deadline) if branch else ''
    fields = upstream.split('\t')
    if (len(fields) != 3 or fields[0] in ('', '.') or not fields[1].startswith('refs/heads/')
            or not fields[2].startswith('refs/remotes/')):
        raise ValueError('The checked-out branch needs a remote upstream')
    return branch, fields[0], fields[1], fields[2]


def _tick(root: Path, directory: Path, state: Path, head: str) -> None:
    if requests.execution_mode() != 'desktop':
        return
    progress = read_progress(directory)
    checked_at = progress.get('checked_at', 0)
    pending_head = progress.get('pending_head')

    def record(phase, reason='', **fields):
        atomic_json(directory / _PROGRESS, dict(fields, phase=phase, reason=reason, head=head,
                                                pending_head=pending_head, checked_at=checked_at, updated_at=time.time()))

    def allowed(expected) -> bool:
        return _enabled(state) and clean_head(root) == expected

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
                    record('waiting' if _enabled(state) else 'disabled')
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
            _git(root, ['fetch', '--no-tags', '--no-recurse-submodules', '--', remote, f'+{ref}:{tracking}'], deadline)
            target = _git(root, ['rev-parse', tracking + '^{commit}'], deadline)
            if target == head:
                return
            if _git(root, ['merge-base', head, target], deadline, allow_failure=True) != head:
                record('deferred', 'The local branch is ahead of or has diverged from its upstream')
                return
            check_transition(root, head, target)
            new_version = version.parse_code_version(_git(root, ['show', f'{target}:{version.VERSION_FILE}'], deadline))
            version.preview_pending(root, directory.parent, target, new_version)
            with permit(exclusive=True, blocking=False, task_class='git'), version.code_lease(directory):
                if reason := training_blocker():
                    record('deferred', reason)
                    return
                if (not allowed(head) or _active_git(root, deadline) or _upstream(root, deadline) != branch
                        or _git(root, ['rev-parse', tracking], deadline) != target
                        or requests.read(directory).get('phase') in requests.ACTIVE):
                    record('deferred', 'The checkout or upgrade request changed during the remote check')
                    return
                atomic_json(directory / _PROGRESS, {
                    'phase': 'checkout', 'head': target, 'before': head, 'checked_at': checked_at,
                    'updated_at': time.time(), 'reason': '',
                })
                if not allowed(head):
                    record('deferred', 'The working tree changed before checkout')
                    return
                _git(root, ['-c', 'merge.autostash=false', 'merge', '--ff-only', '--no-edit', '--no-overwrite-ignore',
                            target], deadline)
                # Exit before importing or executing patch code from the new checkout.
    except (MaintenanceBusy, version.CodeBusy):
        record('deferred', 'Maintenance is in progress')
    except portalocker.exceptions.LockException:
        return
    except (GitUpdateError, OSError, ValueError, sqlite3.Error, SyntaxError,
            version.MigrationError, subprocess.SubprocessError) as exc:
        latest = read_progress(directory)
        if latest.get('phase') == 'checkout':
            # Keep the intended revision until the next invocation reconciles it.
            atomic_json(directory / _PROGRESS, dict(latest, reason=str(exc)))
        else:
            record('error', str(exc))


if __name__ == '__main__':
    from src.automation.scheduling.config import runtime_dir
    from .services import ROOT, STATE

    if sys.argv[1] == '--manual':
        requests.desktop_tick(ROOT, runtime_dir())
    else:
        _tick(ROOT, runtime_dir(), STATE, sys.argv[1])
