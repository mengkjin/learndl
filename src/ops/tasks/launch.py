"""Capture checkout identity at task launch without importing business modules or writing Git state."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import TypedDict

from src.ops.version_patch import MigrationError, code_version
from src.shared.experimental_version import display_version, local_revision

__all__ = ['Launch', 'capture_launch', 'parse_launch']


class Launch(TypedDict):
    base_version: str
    experimental_revision: int | None
    version: str
    commit: str
    dirty: bool | None


def _git(root: Path, *args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if k not in {'GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'}}
    return subprocess.run(['git', '--no-optional-locks', '-C', str(root), *args], capture_output=True,
                          env=env, check=True, timeout=2).stdout.strip()


def capture_launch(root: Path) -> Launch:
    """Sample on each start. A missing or changing checkout cannot certify a commit."""
    stamp = Launch(base_version='', experimental_revision=None, version='', commit='', dirty=None)
    head = b''
    if (root / '.git').exists():
        try:
            head = _git(root, 'rev-parse', '--verify', 'HEAD')
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        base = code_version(root)
        stamp['base_version'] = base
        revision = local_revision(root, base)
        stamp.update(experimental_revision=revision, version=display_version(base, revision))
    except (MigrationError, SyntaxError, ValueError, OSError, RecursionError):
        pass
    if re.fullmatch(rb'[0-9a-f]{40}(?:[0-9a-f]{24})?', head):
        try:
            status = _git(root, 'status', '--porcelain=v2', '--branch', '--no-ahead-behind', '--untracked-files=normal')
            if status.splitlines()[:1] == [b'# branch.oid ' + head]:
                stamp.update(commit=head.decode(), dirty=any(not s.startswith(b'# ') for s in status.splitlines()))
        except (OSError, subprocess.SubprocessError):
            pass
    return stamp


def parse_launch(raw: object) -> Launch | None:
    """Accept only a coherent launch record. Never forward arbitrary fields from logs."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return None
    if not isinstance(raw, dict):
        return None
    base, revision, commit, dirty = (raw.get(k) for k in ('base_version', 'experimental_revision', 'commit', 'dirty'))
    if (not isinstance(base, str) or (base and not re.fullmatch(r'\d+\.\d+\.\d+', base))
            or revision is not None and (type(revision) is not int or revision < 0 or not base)
            or not isinstance(commit, str) or (commit and not re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', commit))
            or (dirty is not None and not isinstance(dirty, bool))):
        return None
    version = display_version(base, revision) if revision is not None else ''
    if version != raw.get('version'):
        return None
    return Launch(base_version=base, experimental_revision=revision, version=version, commit=commit, dirty=dirty)
