"""Identify the checkout containing an explicit file or directory."""
from __future__ import annotations

from pathlib import Path

__all__ = ['find_project_root']


def find_project_root(anchor: str | Path) -> Path:
    """Return the nearest checkout root without loading any machine configuration."""
    resolved = Path(anchor).resolve()
    start = resolved if resolved.is_dir() else resolved.parent
    for parent in (start, *start.parents):
        if (parent / 'pyproject.toml').is_file() and (parent / 'src').is_dir():
            return parent
    raise RuntimeError(f'Cannot locate the learndl checkout from {resolved}')
