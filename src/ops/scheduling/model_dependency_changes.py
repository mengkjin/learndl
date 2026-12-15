"""Record model structure mutations across processes before changing source files."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
from uuid import uuid4

import psutil

from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import atomic_json

from .config import runtime_dir

__all__ = ['dependency_change', 'change_path', 'read_changes', 'change_in_progress']


def change_path() -> Path:
    return runtime_dir() / 'model-dependency-changes.json'


def read_changes(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError('Invalid dependency change log')
        return value
    except FileNotFoundError:
        return {}


def change_in_progress(entry: dict) -> bool:
    if 'pid' not in entry:
        return False
    try:
        return psutil.Process(entry['pid']).create_time() == entry['started']
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


@contextmanager
def dependency_change(*bases: Path) -> Iterator[None]:
    """Keep the affected paths dirty even if a writer exits partway through."""
    from src.proj import PATH

    root = PATH.model.resolve()
    relative = {base.resolve().relative_to(root) for base in bases if base.resolve().is_relative_to(root)}
    paths = sorted(str(path) for path in relative if len(path.parts) == 2 and path.parts[0] != 'archive')
    if not paths:
        yield
        return
    path = change_path()
    token = uuid4().hex
    with output_lock(path):
        rows = read_changes(path)
        rows[token] = {'paths': paths, 'pid': os.getpid(), 'started': psutil.Process().create_time()}
        atomic_json(path, rows)
    try:
        yield
    finally:
        with output_lock(path):
            rows = read_changes(path)
            # A nested mutation can finish first. Keep one completed entry per path.
            for key, entry in list(rows.items()):
                if key != token and 'pid' not in entry and set(entry['paths']) <= set(paths):
                    del rows[key]
            rows[token] = {'paths': paths}
            atomic_json(path, rows)
