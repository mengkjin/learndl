"""Check persisted worker contracts between pinned Git revisions before switching code."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

__all__ = ['check_transition']

_DECLARATION = 'configs/automation/process_contracts.json'
_LEGACY: dict[str, int] = dict.fromkeys(('leases', 'queue', 'ledger', 'resume_ticket'), 1)


def _versions(root: Path, revision: str) -> dict[str, int] | None:
    git = ['git', '-C', str(root)]
    entry = subprocess.check_output([*git, 'ls-tree', revision, '--', _DECLARATION], text=True, timeout=5)
    if not entry:
        return None
    content = subprocess.check_output([*git, 'show', f'{revision}:{_DECLARATION}'], text=True, timeout=5)
    versions = json.loads(content)
    if (not isinstance(versions, dict) or not _LEGACY.keys() <= versions.keys()
            or any(type(version) is not int or version < 1 for version in versions.values())):
        raise ValueError(f'Invalid worker contract versions at {revision}')
    return versions


def check_transition(root: Path, before: str, target: str) -> None:
    """Leave incompatible checkouts for an explicit drain and release-specific migration."""
    old, new = _versions(root, before), _versions(root, target)
    if old is not None and new is None:
        raise ValueError('Worker contract declaration removed from target')
    old, new = old or _LEGACY, new or _LEGACY
    changes = [f'{name} ({old.get(name)} -> {new.get(name)})' for name in sorted(old.keys() | new.keys())
               if old.get(name) != new.get(name)]
    if changes:
        raise ValueError('Worker contract migration required before checkout: ' + ', '.join(changes))
