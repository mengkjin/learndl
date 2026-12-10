"""Store and compare short-window identities alongside preprocessed mmap panels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.proj import Load
from src.proj.db.io.mmap import ArrayMemoryMap
from src.shared.file_ops import atomic_json

__all__ = ['RESUME_KEYS', 'publish_window', 'read_window', 'window_stamps']

RESUME_KEYS = ('day', 'y')
WINDOW_NAME = 'resume-window.json'


def window_stamps(path: Path) -> list[list[int]]:
    mmap = ArrayMemoryMap(path)
    files = (path / 'index.pt', mmap.meta_path, mmap.data_path)
    return [[stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            for stat in (file.stat() for file in files)]


def publish_window(path: Path, values: np.ndarray, dates: np.ndarray, secids: np.ndarray,
                   features: np.ndarray) -> None:
    """Record the recent date digests while the preprocessor owns the writer lock."""
    if path.suffix != '.mmap':
        return
    start = max(0, len(dates) - 400)
    atomic_json(path / WINDOW_NAME, {
        'version': 1, 'stamp': window_stamps(path),
        'axis': [str(values.dtype), list(values.shape[2:]), secids.tolist(), features.tolist()],
        'dates': {str(int(date)): hashlib.sha256(values[:, i].tobytes()).hexdigest()
                  for i, date in enumerate(dates) if i >= start},
    })


def read_window(path: Path):
    if path.suffix != '.mmap':
        return None
    try:
        evidence = json.loads((path / WINDOW_NAME).read_text())
        stamp = window_stamps(path)
        if (evidence['version'] != 1 or evidence['stamp'] != stamp
                or not isinstance(evidence['axis'], list) or not isinstance(evidence['dates'], dict)):
            return None
        index = Load.mmap(path, values=False, index=True)['index']
        return evidence, np.asarray(index['date'], dtype=int), stamp
    except (OSError, ValueError, KeyError, TypeError):
        return None
