"""Read patch progress from the ledger and publish it while task sampling is paused."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import subprocess
import time
from typing import Required, TypedDict

import portalocker

from src.ops import version_patch
from src.shared.experimental_version import display_version, local_revision
from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.console import logger
from src.ops.scheduling import remote_upgrade

__all__ = ['FILENAME', 'PatchSummary', 'PendingPatch', 'GitSnapshot', 'snapshot',
           'project_snapshot', 'publish', 'publisher']

FILENAME = 'version-patch.json'


class PendingPatch(TypedDict):
    id: str
    script: str


class GitSnapshot(TypedDict):
    revision: str
    branch: str | None
    summary: str
    commit_at: int
    checkout_at: int | None


class PatchSummary(TypedDict, total=False):
    status: Required[str]
    applied: str | None
    target: str
    full_version: str
    remaining: int
    sampled_at: Required[float]
    patch: str
    script: str
    attempt: int
    started: float
    finished: float | None
    error: str | None
    output_tail: str
    pending_patches: list[PendingPatch]
    last_applied_patch: str
    last_patch_at: float | None
    git: GitSnapshot
    upstream: remote_upgrade.RemoteUpgrade


def _execution_lease_held(runtime):
    # A surviving child can own the lease after its supervisor exits. A free
    # read lock proves the ledger's running row is awaiting reconciliation.
    try:
        with (runtime / 'scheduling' / 'git_update.lock').open('rb') as stream:
            portalocker.lock(stream, portalocker.LOCK_SH | portalocker.LOCK_NB)
    except portalocker.exceptions.LockException:
        return True
    except FileNotFoundError:
        pass
    return False


def snapshot(root: Path, runtime: Path, *, details: bool = False) -> PatchSummary | None:
    try:
        ledger = version_patch.ledger_path(runtime)
        if not ledger.parent.exists():
            return None
        state = version_patch.status(root, runtime)
        attempt = state['failed']
        recorded_only = attempt and attempt['status'] == 'running' and not _execution_lease_held(runtime)
    except (version_patch.MigrationError, OSError, sqlite3.Error, ValueError, SyntaxError) as exc:
        return {'status': 'unavailable', 'error': str(exc), 'sampled_at': time.time()}

    pending = state['pending']
    if attempt:
        phase = 'unconfirmed' if recorded_only else attempt['status']
    elif state['ready']:
        phase = 'ready'
    elif state['baseline'] is None:
        phase = 'uninitialized'
    elif any(version_patch.version_key(row['patch'].split('/')[0]) > version_patch.version_key(state['applied'])
             for row in state['records']):
        phase = 'partial'
    else:
        phase = 'pending'
    result: PatchSummary = {
        'status': phase, 'applied': state['applied'] if state['baseline'] else None, 'target': state['target'],
        'remaining': len(pending), 'sampled_at': time.time(),
    }
    if pending:
        result.update(patch=pending[0].id, script=Path(pending[0].relative_path).name)
    if details:
        result['pending_patches'] = [
            {'id': patch.id, 'script': Path(patch.relative_path).name} for patch in pending
        ]
        last = max((row for row in state['records'] if row['status'] == 'success'),
                   key=lambda row: row['finished'] or row['started'], default=None)
        if last is not None:
            result.update(last_applied_patch=last['patch'], last_patch_at=last['finished'])
    if attempt:
        result.update(attempt=attempt['attempt'], started=attempt['started'], finished=attempt['finished'],
                      error=attempt['error'])
        if phase == 'running':
            try:
                with Path(attempt['log_path']).open('rb') as stream:
                    size = stream.seek(0, 2)
                    stream.seek(max(0, size - 16384))
                    tail = stream.read(16384).decode('utf-8', errors='replace')
                result['output_tail'] = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', tail)
            except OSError:
                pass  # The ledger can be published before the worker opens its log.
        if phase == 'failed':
            try:
                saved = json.loads(Path(attempt['log_path']).with_name('failure.json').read_text())
                if isinstance(saved, dict) and isinstance(saved.get('error'), str):
                    result['error'] = saved['error']
            except (OSError, ValueError):
                pass  # Older attempts only have the ledger error.
    return result


def _git_snapshot(root: Path) -> GitSnapshot | None:
    def git(*args: str) -> str:
        try:
            return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.DEVNULL,
                                           text=True, errors='replace', timeout=1).rstrip('\n')
        except (OSError, subprocess.SubprocessError):
            return ''

    commit = git('log', '-1', '--format=%H%x00%ct%x00%s', 'HEAD').split('\x00', 2)
    if len(commit) != 3 or not commit[1].isdigit():
        return None
    revision, timestamp, summary = commit
    branch = git('symbolic-ref', '--quiet', '--short', 'HEAD') or None
    head = git('reflog', '-1', '--date=raw', '--format=%H%x00%gD', 'HEAD')
    match = re.fullmatch(re.escape(revision) + r'\x00HEAD@\{([0-9]+) [+-][0-9]{4}\}', head)
    return GitSnapshot(revision=revision, branch=branch, summary=summary, commit_at=int(timestamp),
                       checkout_at=int(match[1]) if match else None)


def project_snapshot(root: Path, runtime: Path) -> PatchSummary:
    """Collect code identity with a read-only ledger snapshot for version dashboards."""
    result: PatchSummary | None = snapshot(root, runtime, details=True)
    if result is None:
        result = {'status': 'not_reported', 'sampled_at': time.time()}
    if 'target' not in result:
        try:
            result['target'] = version_patch.code_version(root)
        except (version_patch.MigrationError, OSError, ValueError, SyntaxError):
            pass
    if 'target' in result:
        try:
            result['full_version'] = display_version(result['target'], local_revision(root, result['target']))
        except (OSError, ValueError):
            result['full_version'] = 'invalid experiment manifest'
    if git := _git_snapshot(root):
        result['git'] = git
    if upstream := remote_upgrade.read(runtime / 'scheduling'):
        result['upstream'] = upstream
    return result


def publish(root, runtime, config):
    """A missing share or failed status read must never change a patch outcome."""
    from .remote_transport import task_key

    try:
        path = RUNTIME_STATE.root(config.shared_root) / task_key(config.source_host) / FILENAME
        RUNTIME_STATE.publish_json(path, dict(host=config.source_host, **project_snapshot(root, runtime)))
    except Exception as exc:
        logger.error('Could not publish version patch status: %s', exc)


def publisher(root, runtime):
    from .remote import settings

    try:
        config, enabled = settings(runtime)
    except Exception as exc:
        logger.error('Could not load remote monitor settings: %s', exc)
        return None
    if enabled:
        return lambda: publish(root, runtime, config)
    return None
