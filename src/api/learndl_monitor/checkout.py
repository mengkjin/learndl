"""Inspect the local checkout without changing the index or working tree."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

__all__ = ['clean_head']


def clean_head(root: Path) -> str | None:
    """Return the local revision only when Git reports a clean work tree."""
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, timeout=5,
            env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'},
        )

    try:
        if git('status', '--porcelain=v1', '--untracked-files=all', '--ignore-submodules=none'):
            return None
        return git('rev-parse', '--verify', 'HEAD').decode().strip() or None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None

