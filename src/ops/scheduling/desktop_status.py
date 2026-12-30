"""Read desktop upgrade progress and determine whether console workers can restart."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sqlite3

from src.ops import patch_ledger as version, upgrade_requests as requests

__all__ = ['FETCH_INTERVAL', 'DESKTOP_PROGRESS', 'read_progress', 'restart_blocked']

FETCH_INTERVAL = 600
DESKTOP_PROGRESS = 'desktop-auto-upgrade.json'


def read_progress(directory: Path) -> dict:
    return requests.read(directory, DESKTOP_PROGRESS)


def restart_blocked(root: Path, directory: Path, *, enabled: Callable[[], bool]) -> bool:
    """Keep new console workers behind checkout and patch verification."""
    progress = read_progress(directory)
    if progress.get('phase') == 'checkout':
        return True
    if not progress.get('pending_head') and (not enabled() or requests.execution_mode() != 'desktop'):
        return False
    try:
        return not version.status(root, directory.parent, required=False)['ready']
    except (version.MigrationError, OSError, sqlite3.Error, ValueError, SyntaxError):
        return True
