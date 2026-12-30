"""Decide business admission and hold shared or exclusive checkout leases."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import sqlite3
import subprocess
from typing import NamedTuple

from src.ops.console import logger
from src.ops.paths import ROOT
from src.ops.patch_ledger import MigrationError, committed_catalog, status, version_key

__all__ = [
    'AdmissionBlock', 'CodeBusy', 'activation', 'admission_block', 'admission_reason',
    'business_lease', 'code_lease', 'has_code_lease', 'needs_migration',
]


class CodeBusy(MigrationError):
    """Code is occupied or the installed data version is not ready for new work."""


def activation(config: dict | None) -> bool:
    return bool(config and config.get('version_patch', config.get('version_autofix')) is True)


_STATUS_ERRORS = (MigrationError, OSError, sqlite3.Error, ValueError, SyntaxError)
_has_code_lease: ContextVar[bool] = ContextVar('version_patch_code_lease', default=False)


class AdmissionBlock(NamedTuple):
    reason: str
    terminal: bool


def needs_migration(root: Path, runtime: Path) -> bool:
    """Route pending work and unreadable state away from the Git fetch path."""
    try:
        state = status(root, runtime)
    except _STATUS_ERRORS:
        return True
    return not state['ready']


def admission_block(root: Path, runtime: Path, *, announce_pending: bool = False) -> AdmissionBlock | None:
    """Describe whether admission waits for a live worker or requires recovery."""
    try:
        state = status(root, runtime)
        if state['baseline'] is None:
            return AdmissionBlock('Version patch ledger is awaiting automatic initialization', False)
        if state['ready']:
            return None
        command = 'python -m src.ops.version_patch'
        if attempt := state['failed']:
            action = (f'{command} status' if attempt['status'] == 'running'
                      else f'{command} retry {attempt["patch"]}')
            return AdmissionBlock(
                f'Version patch {attempt["patch"]} ({attempt["status"]}). See {attempt["log_path"]}. Run {action}',
                attempt['status'] != 'running')
        # A worker can exit between patches in the same version, after changing
        # data but before recording the new applied version or the next attempt.
        applied = version_key(state['applied'])
        if any(version_key(row['patch'].split('/')[0]) > applied for row in state['records']):
            return AdmissionBlock(f'Version migration partially applied. Run {command} apply', True)
        committed_catalog(root, 'HEAD', state['target'])
        if announce_pending:
            logger.info('Version migration pending (%s -> %s). Continuing with current data. Details: %s status',
                        state['applied'], state['target'], command, extra={'console_stderr': True})
    except (*_STATUS_ERRORS, subprocess.SubprocessError) as exc:
        return AdmissionBlock(f'Version migration check failed: {exc}', True)
    return None


def admission_reason(root: Path, runtime: Path, *, announce_pending: bool = False) -> str | None:
    block = admission_block(root, runtime, announce_pending=announce_pending)
    return block.reason if block else None


def has_code_lease() -> bool:
    return _has_code_lease.get()


@contextmanager
def code_lease(scheduling_runtime: Path, *, shared: bool = False):
    import fcntl

    # Close our copy rather than unlocking: a surviving child retains the lease.
    with (scheduling_runtime / 'git_update.lock').open('a') as stream:
        try:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CodeBusy('Code lease occupied') from None
        token = _has_code_lease.set(True)
        try:
            yield stream.fileno()
        finally:
            _has_code_lease.reset(token)


@contextmanager
def business_lease(scheduling_runtime: Path, *, root: Path = ROOT):
    """Hold the patch read lock from the ledger check through script completion."""
    scheduling_runtime.mkdir(parents=True, exist_ok=True)
    with code_lease(scheduling_runtime, shared=True) as fd:
        if reason := admission_reason(root, scheduling_runtime.parent):
            raise CodeBusy(reason)
        yield fd
