"""Filesystem inventory and read-verified archive capture."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import time
from typing import Iterator
from zipfile import ZIP_DEFLATED, ZipFile

__all__ = ['Changed', 'capture', 'fingerprint', 'excluded', 'group', 'model_base', 'model_node', 'open_source', 'quiet_model',
           'source_fingerprint', 'source_io', 'node_manifest', 'PART', 'MAX_BYTES', 'DATA_ARCHIVE', 'CHUNK', 'DAY']

PART = 256 * 1024**2 - 1024 * 1024
MAX_BYTES = 20_000_000_000
CHUNK = 1024**2
DATA_ARCHIVE = 'data/archive'
DAY = re.compile(r'(?<!\d)(20\d{2})(0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)')


class Changed(RuntimeError):
    """The candidate needs to be observed again before capture."""

    def __init__(self, path: str):
        super().__init__(path)
        self.path = path


def excluded(path: str) -> bool:
    if path == DATA_ARCHIVE or path.startswith(DATA_ARCHIVE + '/'):
        return True
    parts = PurePosixPath(path).parts
    name = parts[-1]
    if parts[:2] == ('data', 'Interim') or parts[:2] == ('data', 'interim'):
        return True
    if parts[0] == 'models' and parts[3:4] == ('snapshot',):
        return True
    return (name == '.DS_Store' or name.endswith(('.lock', '-wal', '-shm', '-journal', '.tmp'))
            or '.tmp.' in name or '.locks' in parts or name.endswith('.write-lock'))


def fingerprint(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode]


def source_fingerprint(path: Path, info: os.stat_result) -> list[int]:
    value = fingerprint(info)
    if stat.S_ISREG(info.st_mode) and path.suffix.lower() in {'.sqlite', '.sqlite3', '.db'}:
        try:
            companion = path.with_name(path.name + '-wal').lstat()
        except FileNotFoundError:
            pass
        else:
            value.extend(fingerprint(companion))
    return value


def group(key: str) -> str:
    parts = PurePosixPath(key).parts
    if parts[0] == 'models':
        return '/'.join(parts[:7] if model_node(key) else parts[:3])
    date = DAY.search(parts[-1])
    parents = list(parts[:-1])
    if date:
        if parents and parents[-1] == date[1]:
            parents.pop()
        parents.append(date[1] + '-' + date[2])
    return '/'.join(parents)


def model_base(key: str) -> str:
    return '/'.join(PurePosixPath(key).parts[:3])


def model_node(key: str) -> bool:
    parts = PurePosixPath(key).parts
    return len(parts) >= 8 and parts[0] == 'models' and parts[3] == 'archive' and parts[4].isdigit() and parts[5].isdigit()


def quiet_model(root: Path) -> bool:
    """Observe the writer's lifecycle lock without holding it while reading."""
    lock = root / '.lifecycle.lock'
    try:
        with lock.open('rb') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return True
    except BlockingIOError:
        return False
    return True


@contextmanager
def open_source(path: Path) -> Iterator:
    # Resolve descendants through directory descriptors and reject symlinks
    # even if a parent is swapped between enumeration and opening.
    descriptors: list[int] = []
    try:
        descriptors.append(os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY))
        for part in path.parts[1:-1]:
            descriptors.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                       dir_fd=descriptors[-1]))
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptors[-1])
        with os.fdopen(fd, 'rb') as stream:
            yield stream
    finally:
        for fd in reversed(descriptors):
            os.close(fd)


@contextmanager
def source_io(key: str) -> Iterator[None]:
    """Attach the source member to read failures without masking archive write errors."""
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        raise Changed(key) from exc


def capture(output: Path, entries: list[dict], source: Callable[[str], Path],
            check: Callable[[], None]) -> list[dict]:
    versions = []
    captured = time.time_ns()
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for index, entry in enumerate(entries):
            check()
            key, expected = entry['path'], entry['fingerprint']
            path = source(key)
            name = str(index)
            checksum = hashlib.sha256()
            full_hash: str | None = None
            with ExitStack() as stack:
                with source_io(key):
                    stream = stack.enter_context(open_source(path))
                    if source_fingerprint(path, os.fstat(stream.fileno())) != expected or not stat.S_ISREG(expected[5]):
                        raise Changed(key)
                content = stream
                database = output.with_suffix('.sqlite.tmp')
                try:
                    if entry['sqlite']:
                        with (source_io(key), closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as original,
                              closing(sqlite3.connect(database)) as copy):
                            original.backup(copy, pages=256, progress=lambda *_args: check())
                        content = database.open('rb')
                    start = entry['offset']
                    with source_io(key):
                        content.seek(start)
                    remaining = entry['length'] if not entry['sqlite'] else database.stat().st_size
                    with archive.open(name, 'w', force_zip64=True) as member:
                        while remaining:
                            check()
                            with source_io(key):
                                block = content.read(min(CHUNK, remaining))
                            if not block:
                                raise Changed(key)
                            checksum.update(block)
                            member.write(block)
                            remaining -= len(block)
                    if start == 0 and (entry['sqlite'] or entry['length'] == expected[2]):
                        full_hash = checksum.hexdigest()
                    with source_io(key):
                        if source_fingerprint(path, os.fstat(stream.fileno())) != expected:
                            raise Changed(key)
                finally:
                    if content is not stream:
                        content.close()
                    database.unlink(missing_ok=True)
            versions.append(entry | {'captured_ns': captured, 'member': name, 'sha256': checksum.hexdigest(),
                                     'file_sha256': full_hash})
    for entry in entries:
        check()
        try:
            path = source(entry['path'])
            actual = source_fingerprint(path, path.lstat())
        except OSError as exc:
            raise Changed(entry['path']) from exc
        if actual != entry['fingerprint']:
            raise Changed(entry['path'])
    if versions and model_node(versions[0]['path']):
        _validate_node(versions, source)
    return versions


def node_manifest(key: str, source: Callable[[str], Path]) -> dict:
    """Read the registry used to validate captures and confirm whole-node removal."""
    manifest = source(model_base(key)) / 'metadata' / 'model_manifest.json'
    with source_io(key):
        try:
            with open_source(manifest) as stream:
                records = json.load(stream)
        except ValueError as exc:
            raise Changed(key) from exc
    if not isinstance(records, dict):
        raise Changed(key)
    return records


def _validate_node(versions: list[dict], source: Callable[[str], Path]) -> None:
    key = versions[0]['path']
    node = node_manifest(key, source).get(':'.join(PurePosixPath(key).parts[4:7]))
    expected = node.get('weights') if isinstance(node, dict) else None
    if not isinstance(expected, dict) or not expected:
        raise Changed(key)
    known_weights = {'state_dict.pt', 'boost_dict.pt', 'boost_head.pt'}
    weights = {p.name: entry['sha256'] for entry in versions
               if len((p := PurePosixPath(entry['path'])).parts) == 8 and p.name in known_weights}
    if weights != expected:
        raise Changed(key)
