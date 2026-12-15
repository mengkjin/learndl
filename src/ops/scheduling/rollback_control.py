"""Hold business admission across an interrupted data rollback."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from math import isfinite
import os
from pathlib import Path
from time import time
from uuid import uuid4

import portalocker

from src.shared.file_ops import atomic_json, fsync_dir
from .autofix_store import Store, state_dir

__all__ = [
    'ROLLBACK_TASK', 'ROLLBACK_GROUPS', 'ROLLBACK_REASON', 'RollbackWindow',
    'RollbackRequest', 'active', 'blocks', 'request', 'rollback_admission',
]

ROLLBACK_TASK = 'data_rollback'
ROLLBACK_GROUPS = frozenset({'data', 'independent', 'manual', 'research', 'autofix'})
ROLLBACK_REASON = 'A data rollback is pending or needs recovery'
_MARKER = 'data-rollback.json'


@dataclass(frozen=True)
class RollbackWindow:
    """Frozen inclusive source and derived output windows."""

    trusted: int
    source_start: int
    cutoff: int
    derived_start: int

    def __post_init__(self) -> None:
        if not all(type(value) is int for value in asdict(self).values()):
            raise ValueError('Rollback dates must be integer trading dates')
        if not 19000101 <= self.derived_start <= self.source_start <= self.cutoff <= 99991231:
            raise ValueError('Invalid rollback date range')
        if not 19000101 <= self.trusted < self.source_start:
            raise ValueError('Rollback must start after the trusted trading day')


@dataclass(frozen=True)
class RollbackRequest:
    """Durable identity and scope used by the writer and by checkpointed tasks."""

    id: str
    window: RollbackWindow
    requested_at: float


def _path(directory: Path | None = None) -> Path:
    return (directory if directory is not None else state_dir()) / _MARKER


def active(directory: Path | None = None) -> bool:
    """Any marker, including an unreadable or incomplete one, holds admission."""
    path = _path(directory)
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def blocks(task_class: str, directory: Path | None = None) -> bool:
    """Let independent administrative workers continue while blocking data consumers."""
    from .channels import group_for

    return group_for(task_class) in ROLLBACK_GROUPS and active(directory)


def request(directory: Path | None = None) -> RollbackRequest | None:
    """Read the frozen request or fail closed on a corrupt marker."""
    path = _path(directory)
    if not active(directory):
        return None
    try:
        if path.is_symlink():
            raise ValueError('Invalid rollback marker path')
        value = json.loads(path.read_text())
        if (value['version'] != 1 or type(value['requested_at']) not in (int, float)
                or not isfinite(value['requested_at']) or value['requested_at'] <= 0):
            raise ValueError('Invalid rollback marker schema')
        identity = value['id']
        if type(identity) is not str or len(identity) != 32 or any(c not in '0123456789abcdef' for c in identity):
            raise ValueError('Invalid rollback identity')
        return RollbackRequest(identity, RollbackWindow(**value['window']), value['requested_at'])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError('Rollback state is unreadable. Restore its ledger before reopening admission.') from exc


@contextmanager
def rollback_admission(
    window: RollbackWindow, *, directory: Path | None = None,
    preflight: Callable[[RollbackRequest], None] | None = None,
) -> Iterator[RollbackRequest]:
    """Drain the affected lanes and release them only after the writer verifies its outputs.

    The caller must complete required preflight before entering and raise on any
    incomplete write or verification. A failed drain, exception, or process exit
    leaves the same request available for a later attempt. A rejected read-only
    preflight may release a request whose write plan has not been recorded.
    """
    from . import channels
    from .config import installed_config
    from .install_flow import check_business_tasks
    from .maintenance_gate import permit, require_outer_admission
    from .task_pause import preserve_calendar_slots

    control = state_dir()
    if directory is not None and directory != control:
        raise ValueError('Rollback must use the active Watchdog control directory')
    require_outer_admission(control)
    Store(control)
    if (installed_config() or {}).get('rollback_admission') != 1 or not channels.enabled():
        raise RuntimeError('Rollback needs the current Watchdog admission protocol installed.')
    with portalocker.Lock(str(control / 'data-rollback.lock'), timeout=0):
        with portalocker.Lock(str(control / 'admission.lock'), mode='r+', timeout=10):
            pending = request(control)
            if pending is None:
                pending = RollbackRequest(uuid4().hex, window, time())
                atomic_json(_path(control), {'version': 1, **asdict(pending)})
            elif pending.window != window:
                raise ValueError(f'An unfinished rollback already has a different window: {pending.window}')
        def release() -> None:
            with portalocker.Lock(str(control / 'admission.lock'), mode='r+', timeout=10):
                preserve_calendar_slots(control, time())
                _path(control).unlink()
                fsync_dir(control)

        with permit(directory=control, code=True, task_class=ROLLBACK_TASK,
                    exclusive_groups=ROLLBACK_GROUPS):
            # The lane locks prove current workers drained. Also check recognized
            # legacy launchers that might not own any of those locks.
            check_business_tasks({'impact': {'mode': 'exclusive'}}, exclude_pid=os.getpid())
            if preflight is not None:
                try:
                    preflight(pending)
                except (ValueError, FileNotFoundError):
                    release()
                    raise
            # Installed backup scans can span many ticks. Invalidate a partial inventory
            # before any writes, even if the worker never sees the active marker.
            atomic_json(control / 'backup-generation.json', {'rollback': pending.id})
            yield pending
            release()
