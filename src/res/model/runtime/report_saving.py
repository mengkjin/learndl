"""Schedule model evaluation outputs without coupling the report format to project runtime."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
from pathlib import Path

from src.proj import Logger
from src.proj.db.io.async_saver import AsyncSaver
from src.shared.model_report import write_report

__all__ = ['save_report']


def save_report(path: Path, frames: Mapping, *, prefix: str) -> Future:
    """Schedule evaluation writes and return the future that owns their result."""
    if path.suffix == '.xlsx':
        return AsyncSaver.dfs(frames, path, prefix=prefix)

    def save():
        write_report(path, frames)
        Logger.footnote(f'{prefix} saved to {path}', vb_level=2)
    return AsyncSaver.submit(save)
