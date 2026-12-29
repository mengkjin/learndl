"""Serialize cooperating writers of one filesystem output."""
from __future__ import annotations

__all__ = [
    'output_lock',
]

import os
from contextlib import contextmanager
from pathlib import Path
from threading import local

import portalocker

_held = local()


@contextmanager
def output_lock(path: Path):
    path = path.parent.resolve() / path.name
    owner = os.getpid()
    held: set[tuple[int, Path]] = getattr(_held, 'paths', set())
    _held.paths = held
    key = owner, path
    if key in held:
        yield
        return
    sidecar = path.with_name(f'.{path.name}.write-lock')
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with sidecar.open('a+b') as handle:
            portalocker.lock(handle, portalocker.LOCK_EX)
            # A previous owner can unlink the sidecar while this opener waits.
            # Only the owner of the currently linked inode may enter.
            if os.fstat(handle.fileno()).st_nlink == 0:
                continue
            held.add(key)
            try:
                yield
            finally:
                held.remove(key)
                # Windows requires a stable sidecar while other handles are open.
                if os.name == 'posix':
                    sidecar.unlink()
            return
