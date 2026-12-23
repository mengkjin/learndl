"""Persist observations of the upstream release without inspecting or switching the worktree."""

from __future__ import annotations

__all__ = ['record', 'read', 'PendingPatch', 'RemoteUpgrade']

import json
from pathlib import Path
import sqlite3
import subprocess
import time
from typing import Literal, Required, TypedDict, cast

from src.ops import version_patch
from src.ops.console import logger
from src.shared.file_ops import atomic_json
from src.shared.experimental_version import display_version, history

_FNAME = 'remote-upgrade.json'


class PendingPatch(TypedDict):
    id: str
    script: str


class RemoteUpgrade(TypedDict, total=False):
    status: Required[Literal['current', 'stale', 'unavailable']]
    checked_at: Required[float]
    sampled_at: float
    version: str
    full_version: str
    revision: str
    applied: str
    pending_patches: list[PendingPatch]


def read(directory: Path) -> RemoteUpgrade | None:
    try:
        data = json.loads((directory / _FNAME).read_text())
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and data.get('status') in ('current', 'stale', 'unavailable'):
        return cast(RemoteUpgrade, data)
    return None


def record(root: Path, directory: Path, revision: str | None, source: str | None = None,
           manifest: str | None = None) -> None:
    """A failed probe preserves the last successful observation and its timestamp."""
    now = time.time()
    data: RemoteUpgrade = {'status': 'unavailable', 'checked_at': now}
    try:
        if revision is not None and source is not None:
            target = version_patch.parse_code_version(source)
            data.update(status='current', sampled_at=now, version=target, revision=revision,
                        full_version=display_version(target, len(history(target, manifest))))
            try:
                plan = version_patch.preview_pending(root, directory.parent, revision, target)
            except (OSError, ValueError, sqlite3.Error, version_patch.MigrationError, subprocess.SubprocessError) as exc:
                logger.info('Remote patch list unavailable: %s', type(exc).__name__)
            else:
                data['applied'] = plan['applied']
                data['pending_patches'] = [
                    {'id': patch.id, 'script': Path(patch.relative_path).name} for patch in plan['pending']
                ]
    except (OSError, ValueError, SyntaxError, version_patch.MigrationError, subprocess.SubprocessError) as exc:
        logger.info('Remote release version unavailable: %s', type(exc).__name__)

    if data['status'] == 'unavailable' and (prior := read(directory)) and 'sampled_at' in prior:
        data = prior.copy()
        data.update(status='stale', checked_at=now)

    try:
        atomic_json(directory / _FNAME, data)
    except OSError as exc:
        logger.warning('Could not save remote release observation: %s', exc)
