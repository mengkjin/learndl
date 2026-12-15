"""Read Git revision information without starting project services."""
from __future__ import annotations

import os
import subprocess

__all__ = ['git_head']


def git_head(cwd: str | os.PathLike[str] | None = None) -> str | None:
    """Return the repository's HEAD hash, or None if unavailable."""
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            text=True,
            stderr=subprocess.DEVNULL,
            cwd=cwd,
            timeout=5,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None
