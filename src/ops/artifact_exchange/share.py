"""Publication and cleanup policies for the existing Syncthing directories."""
from __future__ import annotations

import hashlib
import json
import re
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.shared.artifact_config import PACKAGE_DIRECTORY, TASK_LOG_CLEANUP
from src.shared.file_ops import atomic_bytes, atomic_json, fsync_dir, real_tree

__all__ = ['component', 'copy_frozen', 'Cleanup', 'ShareRoute', 'PACKAGES', 'STORAGE_REPORTS', 'RUNTIME_STATE',
           'TASK_LOGS', 'EXPIRING_TASK_LOGS']

Cleanup = Literal['keep', 'on_receive', 'publisher_expiry', 'receiver_archive']


def copy_frozen(source: Path, target: Path) -> None:
    """Copy a regular file into private staging and reject changes during capture."""
    before = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f'Source changed during snapshot: {source}')


def component(value):
    """Readable filesystem identity without collapsing distinct original names."""
    value = str(value)
    clean = re.sub(r'[^a-zA-Z0-9_.@-]+', '_', value).strip('._-')[:96] or 'unnamed'
    return clean if clean == value else clean + '_' + hashlib.sha256(value.encode()).hexdigest()[:10]


@dataclass(frozen=True)
class ShareRoute:
    directory: str
    cleanup: Cleanup
    retention: int | None = None

    def root(self, shared: Path) -> Path:
        return Path(shared) / self.directory

    @staticmethod
    def require_share(shared: Path):
        if not (real_tree(shared) / '.stfolder').exists():
            raise ValueError('Syncthing folder marker missing')

    @staticmethod
    def install(staged: Path, target: Path):
        """Install a staged file on the same filesystem."""
        for attempt in range(3):
            try:
                real_tree(target.parent).mkdir(parents=True, exist_ok=True)
                os.replace(staged, real_tree(target))
                break
            except FileNotFoundError:
                # A synchronized removal of an empty directory can race publication.
                if attempt == 2 or not staged.exists():
                    raise
        fsync_dir(target.parent)

    @staticmethod
    def publish_bytes(target: Path, data: bytes):
        atomic_bytes(real_tree(target), data)

    @staticmethod
    def publish_json(target: Path, value: dict):
        atomic_json(real_tree(target), value)

    @staticmethod
    def document(path: Path):
        try:
            value = json.loads(real_tree(path).read_bytes())
        except (FileNotFoundError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def remove(self, path: Path, *, after: Cleanup):
        if self.cleanup != after or after == 'keep':
            raise ValueError('Cleanup does not match the share route policy')
        path = real_tree(path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
        if path.parent.is_dir():
            fsync_dir(path.parent)


PACKAGES = ShareRoute(PACKAGE_DIRECTORY, 'on_receive')
STORAGE_REPORTS = ShareRoute('persistent/storage_insights', 'keep')
RUNTIME_STATE = ShareRoute('runtime', 'keep')
TASK_LOGS = ShareRoute('runtime', TASK_LOG_CLEANUP, 7 * 24 * 3600)
EXPIRING_TASK_LOGS = ShareRoute('runtime', 'publisher_expiry', TASK_LOGS.retention)
