"""A bounded handoff from continuous maintenance to an ordinary Git checkout."""
from __future__ import annotations

__all__ = ['REQUEST', 'begin', 'pending', 'ready_to_yield']

from collections.abc import Callable
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import TypedDict

import portalocker
import psutil

from src.shared.file_ops import atomic_json

from .autofix_store import Store
from .maintenance_notice import flock_holders
from .run_store import RunStore

REQUEST = 'Git update ready for a continuous-maintenance checkpoint'
_HANDOFF_SECONDS = 60.


class _Handoff(TypedDict):
    updater: int
    runner: int
    worker: int
    requested_at: float
    expires_at: float


def _path(store: Store) -> Path:
    return store.directory / 'git-continuous-handoff.json'


def _pending(store: Store) -> _Handoff | None:
    try:
        row: _Handoff = json.loads(_path(store).read_text())
        if (row['requested_at'] <= time.time() < row['expires_at'] and
                min(row['updater'], row['runner'], row['worker']) > 0):
            return row
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def pending(store: Store) -> bool:
    """Whether a live Git worker still owns the temporary admission request."""
    from .config import runtime_dir

    request = _pending(store)
    if not request:
        return False
    git_worker = runtime_dir() / 'git-worker.lock'
    locks = flock_holders(git_worker)
    return bool(locks and locks[git_worker] == {('WRITE', request['updater'])} and _pending(store) == request)


def _lease_owners(directory: Path, runtime: Path, updater: int) -> tuple[int, set[int]] | None:
    supervisor = runtime / 'data-maintenance' / 'supervisor.lock'
    gate = directory / 'gate.lock'
    code = runtime / 'git_update.lock'
    git_worker = runtime / 'git-worker.lock'
    locks = flock_holders(supervisor, gate, code, git_worker)
    if not locks or locks[git_worker] != {('WRITE', updater)} or len(locks[supervisor]) != 1:
        return None
    mode, runner = next(iter(locks[supervisor]))
    if mode != 'WRITE' or runner <= 0 or locks[gate] != {('READ', runner)}:
        return None
    code_holders = {pid for kind, pid in locks[code] if kind == 'READ' and pid > 0}
    if ('READ', runner) in locks[code] and len(code_holders) == len(locks[code]):
        return runner, code_holders
    return None


def ready_to_yield(store: Store, runtime: Path) -> bool:
    request = _pending(store)
    if not request or request['worker'] != os.getpid():
        return False
    # Code readers can arrive before checking business admission. A checkpoint
    # rechecks the actual leases so an intervening reader can finish first.
    owners = _lease_owners(store.directory, runtime, request['updater'])
    return bool(owners and owners[0] == request['runner'] and owners[1] <= {request['runner'], request['worker']}
                and _pending(store) == request)


def _verified_run(runtime: Path, runner: int):
    from .data_maintenance import TASK

    for run in RunStore(runtime / 'runs.sqlite').active():
        if (not run.get('git_handoff') or run.get('owner') != TASK or
                run.get('runner_pid') != runner or run['phase'] != 'running'):
            continue
        try:
            if (abs(psutil.Process(runner).create_time() - run['runner_created']) < .01 and
                    abs(psutil.Process(run['pid']).create_time() - run['process_created']) < .01):
                return run
        except (psutil.Error, KeyError, TypeError):
            continue
    return None


@contextmanager
def begin(store: Store, runtime: Path, other_business: Callable[[str], str | None]):
    """Publish under admission.lock while the caller holds the Git worker lock."""
    from .task_pause import paused

    deadline = None
    updater = os.getpid()
    try:
        with portalocker.Lock(store.directory / 'admission.lock', mode='r+', timeout=0):
            if (not paused(store.directory, scope='system', admission_locked=True)
                    and (owners := _lease_owners(store.directory, runtime, updater))):
                runner, code_holders = owners
                run = _verified_run(runtime, runner)
                # ScriptTool can open a second code lease in the registered child.
                if run and code_holders <= {runner, run['pid']} and not other_business(run['id']):
                    now = time.time()
                    deadline = time.monotonic() + _HANDOFF_SECONDS
                    atomic_json(_path(store), _Handoff(updater=updater, runner=runner, worker=run['pid'], requested_at=now,
                                                       expires_at=now + _HANDOFF_SECONDS))
        yield deadline
    finally:
        if deadline is not None:
            _path(store).unlink(missing_ok=True)
