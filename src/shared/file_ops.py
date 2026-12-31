"""Filesystem helpers for atomic writes and path validation."""
from __future__ import annotations
from hashlib import file_digest
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

__all__ = ['atomic_bytes', 'atomic_json', 'fsync_dir', 'real_tree', 'file_stat_fingerprint', 'file_sha256', 'move_no_replace']


@contextmanager
def _atomic_path(path: str | Path, *, replace: bool = True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + uuid4().hex)
    try:
        yield tmp
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
        fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_bytes(path: str | Path, value: bytes, *, replace: bool = True) -> None:
    """Publish complete bytes, optionally reserving the path only if absent."""
    with _atomic_path(path, replace=replace) as tmp, tmp.open('xb') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path: str | Path, value) -> None:
    """Stream JSON to a temporary file and publish it as UTF-8."""
    with _atomic_path(path) as tmp, tmp.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def fsync_dir(path):
    if os.name == 'nt':
        # Windows cannot open directories through the CRT file descriptor API.
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def move_no_replace(source: Path, target: Path) -> None:
    """Move a file or directory atomically on one volume, refusing existing destinations."""
    import ctypes
    import sys

    system = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(target)
    if sys.platform == 'darwin':
        status = system.renamex_np(old, new, 4)  # RENAME_EXCL
    elif sys.platform.startswith('linux'):
        status = system.renameat2(-100, old, -100, new, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise ValueError('This move requires an atomic no-replace rename')
    if status:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
    fsync_dir(source.parent)
    fsync_dir(target.parent)


def real_tree(path):
    path = Path(path).absolute()
    for p in (path, *path.parents):
        if p.is_symlink():
            raise ValueError(f'Symbolic link refused: {p}')
    return path


def file_stat_fingerprint(path: str | Path) -> list[str | int | None]:
    """Include absent inputs and retain the positional metadata of existing snapshot manifests."""
    path = Path(path)
    try:
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    except FileNotFoundError:
        return [str(path), None]


def file_sha256(path: str | Path) -> str:
    """Read a file incrementally and return its SHA-256 digest as lowercase hex."""
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()
