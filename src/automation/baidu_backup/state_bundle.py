"""Capture and inspect a bounded archive of independently restorable state."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
from stat import S_ISREG
from tempfile import TemporaryDirectory
from time import monotonic, time_ns
from typing import Literal
from zipfile import ZIP_DEFLATED, ZipFile

from .state_crypto import MAX_STATE_BYTES

__all__ = ['BasePoint', 'StateSource', 'capture_state', 'inspect_state']

_MAX_ENTRIES = 512
_DIGEST = re.compile(r'[0-9a-f]{64}')
_ID = re.compile(r'[0-9a-f]{32}')
_COMPONENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')
_EXCLUDED = {'credential.json', 'model_ticket_peer.json', 'remote_operations_peer.json',
             'worker.json', 'private_key', 'authorized_keys', 'known_hosts'}


@dataclass(frozen=True)
class BasePoint:
    """Identify the data and model commit that an archive depends on."""
    sequence: int
    batch_id: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        if (type(self.sequence) is not int or not 0 < self.sequence < 10**16 or
                not isinstance(self.batch_id, str) or _ID.fullmatch(self.batch_id) is None or
                not isinstance(self.manifest_sha256, str) or _DIGEST.fullmatch(self.manifest_sha256) is None):
            raise ValueError('Invalid base backup identity')

    def binding(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, separators=(',', ':')).encode('ascii')


@dataclass(frozen=True)
class StateSource:
    """One artifact selected by the owner of a business ledger."""
    key: str
    path: Path
    kind: Literal['sqlite', 'document']
    required: bool = True
    scrub_columns: tuple[tuple[str, str], ...] = ()


def _key(value: str) -> str:
    path = PurePosixPath(value)
    if (str(path) != value or path.is_absolute() or len(path.parts) < 2
            or any(not _COMPONENT.fullmatch(part) for part in path.parts)
            or any(part.casefold() in _EXCLUDED or part.casefold().endswith(
                ('.pem', '.key', '.lock', '-wal', '-shm', '.tmp')) for part in path.parts)):
        raise ValueError('Invalid state bundle member name')
    return value


def _fingerprint(path: Path) -> tuple[int, int, int, int, int]:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError('State source path contains a symbolic link')
    state = path.stat(follow_symlinks=False)
    if not S_ISREG(state.st_mode):
        raise ValueError('State source is not a regular file')
    return state.st_dev, state.st_ino, state.st_size, state.st_ctime_ns, state.st_mtime_ns


def _read(path: Path, budget: int) -> bytes:
    with path.open('rb') as stream:
        raw = stream.read(budget + 1)
    if len(raw) > budget:
        raise ValueError('State bundle exceeded its byte budget')
    return raw


def _snapshot(source: Path, output: Path, budget: int, deadline: float,
              scrub_columns: tuple[tuple[str, str], ...]) -> bytes:
    """Read a live SQLite database via its own consistent online backup API."""
    with (closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=.3)) as origin,
          closing(sqlite3.connect(output)) as copy):
        page_size = origin.execute('PRAGMA page_size').fetchone()[0]
        pages = origin.execute('PRAGMA page_count').fetchone()[0]
        if page_size * pages > budget:
            raise ValueError('SQLite state exceeds its backup budget')

        def progress(_status: int, _remaining: int, total: int) -> None:
            if monotonic() >= deadline or total * page_size > budget:
                raise TimeoutError('SQLite state backup exceeded its budget')

        origin.backup(copy, name='main', pages=128, progress=progress, sleep=.025)
        if scrub_columns:
            copy.execute('PRAGMA secure_delete=ON')
            for table, column in scrub_columns:
                if not all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', item) for item in (table, column)):
                    raise ValueError('Invalid private-column registration')
                known_columns = {row[1] for row in copy.execute(f'PRAGMA table_info("{table}")')}
                if column not in known_columns:
                    raise ValueError('The registered task snapshot schema changed')
                copy.execute(f'UPDATE "{table}" SET "{column}"=?', ('',))
            copy.commit()
            copy.execute('VACUUM')
        if copy.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise sqlite3.DatabaseError('SQLite snapshot failed integrity check')
    content = _read(output, budget)
    output.unlink()
    return content


def capture_state(
    sources: Sequence[StateSource], *, host: str, git_revision: str, base: BasePoint, staging: Path,
) -> bytes:
    """Freeze an allowlisted collection with a short before/after consistency check."""
    if (not _COMPONENT.fullmatch(host) or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', git_revision)
            or not 0 < len(sources) <= _MAX_ENTRIES):
        raise ValueError('Invalid host, checkout or state inventory')
    by_key = {_key(source.key): source for source in sources}
    if len(by_key) != len(sources):
        raise ValueError('Duplicate state member')
    files: dict[str, dict[str, object]] = {}
    coverage: dict[str, str] = {}
    signatures: dict[str, tuple[int, int, int, int, int] | None] = {}
    wal_signatures: dict[Path, tuple[int, int, int, int, int] | None] = {}
    budget = MAX_STATE_BYTES - 256 * 1024
    output = BytesIO()
    started = time_ns()
    deadline = monotonic() + 12
    with TemporaryDirectory(prefix='state-capture-', dir=staging) as folder, ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for key, source in by_key.items():
            if monotonic() >= deadline:
                raise TimeoutError('State capture exceeded its time budget')
            path = source.path.absolute()
            _key('source/' + path.name)
            try:
                before = _fingerprint(path)
            except FileNotFoundError:
                if source.required:
                    raise
                signatures[key] = None
                coverage[key] = 'missing'
                continue
            signatures[key] = before
            if source.kind == 'sqlite':
                # Check the WAL as well as the main file to detect intervening writers.
                wal = path.with_name(path.name + '-wal')
                wal_signatures[wal] = _wal(wal)
                raw = _snapshot(path, Path(folder) / 'sqlite.db', budget, deadline, source.scrub_columns)
                if wal_signatures[wal] != _wal(wal):
                    raise ValueError('SQLite state changed during snapshot')
            elif source.kind == 'document':
                raw = _read(path, budget)
            else:
                raise ValueError('Unknown state source type')
            budget -= len(raw)
            archive.writestr(key, raw)
            files[key] = {'kind': source.kind, 'sha256': sha256(raw).hexdigest(), 'size': len(raw)}
            if source.scrub_columns:
                files[key]['scrubbed_columns'] = [f'{table}.{column}' for table, column in source.scrub_columns]
        for key, source in by_key.items():
            try:
                after = _fingerprint(source.path.absolute())
            except FileNotFoundError:
                after = None
            if after != signatures[key]:
                raise ValueError('Runtime state changed during capture')
        if any(_wal(path) != before for path, before in wal_signatures.items()):
            raise ValueError('SQLite state changed before archive commit')
        if not files:
            raise ValueError('No eligible runtime state was captured')
        summary = {'format': 1, 'host': host, 'git_revision': git_revision, 'base': asdict(base),
                   'started_ns': started, 'finished_ns': time_ns(), 'files': files, 'coverage': coverage}
        archive.writestr('manifest.json', json.dumps(summary, sort_keys=True, separators=(',', ':')))
    if output.tell() > MAX_STATE_BYTES:
        raise ValueError('State archive exceeds its byte budget')
    return output.getvalue()


def _wal(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        return _fingerprint(path)
    except FileNotFoundError:
        return None


def inspect_state(payload: bytes) -> dict:
    """Validate the decoded bundle without extracting it into a user's directory."""
    if not payload or len(payload) > MAX_STATE_BYTES:
        raise ValueError('Invalid state archive size')
    with ZipFile(BytesIO(payload), 'r') as archive:
        names = archive.namelist()
        if ('manifest.json' not in names or len(set(names)) != len(names) or len(names) > _MAX_ENTRIES + 1
                or sum(info.file_size for info in archive.infolist()) > MAX_STATE_BYTES):
            raise ValueError('Invalid state archive inventory')
        manifest = json.loads(archive.read('manifest.json'))
        if type(manifest.get('format')) is not int or manifest['format'] != 1:
            raise ValueError('Unknown state manifest version')
        BasePoint(**manifest['base'])
        if set(manifest['files']) != set(names) - {'manifest.json'}:
            raise ValueError('State archive members differ from the manifest')
        for key, entry in manifest['files'].items():
            raw = archive.read(_key(key))
            if entry['kind'] not in ('sqlite', 'document') or len(raw) != entry['size'] or sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('State archive member checksum mismatch')
    return manifest
