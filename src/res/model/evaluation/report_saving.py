"""Schedule model evaluation outputs without coupling the report format to project runtime."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
from pathlib import Path

import pandas as pd

from src.proj import Logger
from src.proj.db.io.async_saver import AsyncSaver
from src.shared.model_report import write_report, write_report_snapshot

__all__ = ['save_report', 'save_report_snapshot']


def save_report_snapshot(path: Path, frame: pd.DataFrame) -> Future:
    """Schedule a display table with its existing header and row labels."""
    return AsyncSaver.submit(write_report_snapshot, path, frame)


def save_report(path: Path, frames: Mapping, *, prefix: str) -> Future:
    """Schedule evaluation writes and return the future that owns their result."""
    if path.suffix == '.xlsx':
        return AsyncSaver.dfs(frames, path, prefix=prefix)

    def save():
        write_report(path, frames)
        Logger.footnote(f'{prefix} saved to {path}', vb_level=2)
    return AsyncSaver.submit(save)
