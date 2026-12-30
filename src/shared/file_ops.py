"""Filesystem helpers for atomic writes and path validation."""
from __future__ import annotations
from hashlib import file_digest
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

__all__ = ['atomic_bytes', 'atomic_json', 'fsync_dir', 'real_tree', 'file_stat_fingerprint', 'file_sha256']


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
