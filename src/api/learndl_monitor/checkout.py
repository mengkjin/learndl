"""Inspect the local checkout without changing the index or working tree."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

__all__ = ['clean_head', 'checkout_status']


def clean_head(root: Path) -> str | None:
    """Return the local revision only when Git reports a clean work tree."""
    return checkout_status(root)[0]


def checkout_status(root: Path) -> tuple[str | None, str]:
    """Distinguish local edits from a failed Git check in the same observation."""
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, timeout=5,
            env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'},
        )

    try:
        if git('status', '--porcelain=v1', '--untracked-files=all', '--ignore-submodules=none'):
            return None, 'dirty'
        head = git('rev-parse', '--verify', 'HEAD').decode().strip()
        return (head, '') if head else (None, 'git_unavailable')
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None, 'git_unavailable'

