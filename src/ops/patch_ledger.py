"""Inspect patch catalogs, version files and ledger snapshots without starting a patch worker."""
from __future__ import annotations

import ast
from collections.abc import Collection
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time
from typing import Literal, TypedDict, cast

from src.ops.paths import ROOT

__all__ = [
    'MIN_DATA_VERSION', 'VERSION_FILE', 'PATCH_DIRECTORY', 'DEFAULT_TIMEOUT', 'VERSION', 'FILENAME',
    'MigrationError', 'version_key', 'code_version', 'parse_code_version', 'Patch', 'AttemptRecord',
    'MigrationStatus', 'discover', 'ledger_path', 'connect', 'read_state', 'inspect', 'preview_pending',
    'status', 'git', 'committed_catalog', 'support_paths',
]

MIN_DATA_VERSION = '0.7.1'
_FIRST_ACTIVE_PATCH_RELEASE = (0, 8, 0)
VERSION_FILE = 'src/__version__.py'
PATCH_DIRECTORY = 'scripts/.version_patch'
_LEGACY_PATCH_DIRECTORY = 'scripts/.version_autofix'
DEFAULT_TIMEOUT = 1800
VERSION = re.compile(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)')
FILENAME = re.compile(r'([0-9]{3,})_([a-z][a-z0-9_]*)\.py')


class MigrationError(RuntimeError):
    """The migration cannot safely advance."""


def version_key(version: str) -> tuple[int, ...]:
    if not isinstance(version, str) or not VERSION.fullmatch(version):
        raise MigrationError(f'Invalid project version: {version!r}')
    return tuple(map(int, version.split('.')))


def code_version(root: Path) -> str:
    return parse_code_version((root / VERSION_FILE).read_bytes())


def parse_code_version(source: str | bytes) -> str:
    body = ast.parse(source).body
    if (len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1
            or not isinstance(body[0].targets[0], ast.Name)
            or body[0].targets[0].id != '__version__' or not isinstance(body[0].value, ast.Constant)):
        raise MigrationError(f'Expected one literal __version__ assignment in {VERSION_FILE}')
    version = body[0].value.value
    if not isinstance(version, str):
        raise MigrationError(f'Expected a string version in {VERSION_FILE}')
    version_key(version)
    return version


@dataclass(frozen=True)
class Patch:
    id: str
    version: str
    number: int
    relative_path: str
    digest: str
    timeout: int


class AttemptRecord(TypedDict):
    """One durable attempt loaded from the migration ledger."""

    id: str
    patch: str
    path: str
    digest: str
    commit_hash: str
    host: str
    attempt: int
    started: float
    finished: float | None
    status: Literal['running', 'success', 'failed', 'interrupted']
    error: str | None
    log_path: str


class MigrationStatus(TypedDict):
    """Snapshot of code, data and patch progress on one checkout."""

    target: str
    baseline: str | None
    applied: str
    pending: list[Patch]
    records: list[AttemptRecord]
    failed: AttemptRecord | None
    ready: bool


def _patch_timeouts(content: bytes, name: str) -> dict[str, int]:
    timeouts = json.loads(content)
    if not isinstance(timeouts, dict) or any(type(value) is not int or value < 1 for value in timeouts.values()):
        raise MigrationError(f'Expected positive integer seconds in {name}')
    return timeouts


def discover(root: Path, target: str) -> dict[str, Patch]:
    directory = root / PATCH_DIRECTORY
    if directory.is_symlink() or directory.parent.is_symlink():
        raise MigrationError(f'Symlink is not allowed: {PATCH_DIRECTORY}')
    if not directory.exists():
        return {}
    patches = []
    for folder in directory.iterdir():
        if not VERSION.fullmatch(folder.name):
            continue
        if folder.is_symlink() or not folder.is_dir():
            raise MigrationError(f'Expected a version directory: {folder.name}')
        if version_key(folder.name) > version_key(target):
            continue
        manifest = folder / 'timeouts.json'
        if manifest.is_symlink():
            raise MigrationError(f'Symlink is not allowed: {manifest.relative_to(root)}')
        timeouts = _patch_timeouts(manifest.read_bytes(), str(manifest.relative_to(root))) if manifest.exists() else {}
        seen = set()
        names = set()
        for path in folder.glob('*.py'):
            match = FILENAME.fullmatch(path.name)
            if not match or path.is_symlink() or not path.is_file():
                raise MigrationError(f'Invalid patch file: {path.relative_to(root)}')
            number = int(match[1])
            if number in seen:
                raise MigrationError(f'Duplicate patch number {number} in {folder.name}')
            seen.add(number)
            names.add(path.name)
            relative = path.relative_to(root).as_posix()
            patches.append(Patch(f'{folder.name}/{number:03d}', folder.name, number, relative,
                                 hashlib.sha256(path.read_bytes()).hexdigest(), timeouts.get(path.name, DEFAULT_TIMEOUT)))
        if timeouts.keys() - names:
            raise MigrationError(f'Unknown patch in {manifest.relative_to(root)}')
    return {patch.id: patch for patch in sorted(patches, key=lambda item: (version_key(item.version), item.number))}


def ledger_path(runtime: Path) -> Path:
    current = runtime / 'version_patch'
    legacy = runtime / 'version_autofix'
    if legacy.exists() or legacy.is_symlink():
        if current.exists() or current.is_symlink():
            raise MigrationError('Both version patch state directories exist; restore a single authoritative ledger')
        return legacy / 'ledger.sqlite'
    return current / 'ledger.sqlite'


def connect(runtime: Path, *, readonly: bool = False) -> sqlite3.Connection:
    path = ledger_path(runtime)
    db = sqlite3.connect(path.as_uri() + ('?mode=ro' if readonly else '?mode=rw'), uri=True)
    db.row_factory = sqlite3.Row
    return db


def read_state(db: sqlite3.Connection) -> tuple[str | None, str | None]:
    row = db.execute('SELECT baseline, applied FROM state WHERE id=1').fetchone()
    if row is None:
        raise MigrationError('Invalid version migration state')
    baseline, applied = row
    if baseline is None and applied is None:
        return None, None
    if not isinstance(baseline, str) or not isinstance(applied, str):
        raise MigrationError('Invalid version migration state')
    if version_key(applied) < version_key(baseline):
        raise MigrationError('Applied version precedes the baseline')
    return baseline, applied


def _first_payload(directory: Path, *, ignored_files: Collection[Path] = (), receipts_only: bool = False) -> Path | None:
    """Ignore empty scaffolding and harmless checkout metadata."""
    stack = [directory]
    while stack:
        path = stack.pop()
        if path.is_symlink():
            return path
        if (path in ignored_files or path.name == '.DS_Store') and path.is_file():
            continue
        try:
            stack.extend(path.iterdir())
        except FileNotFoundError:
            continue
        except NotADirectoryError:
            if not receipts_only or path.name == 'delivery.json':
                return path
    return None


def _fresh_baseline(root: Path, runtime: Path, target: str) -> str:
    """Allow automatic adoption only before versioned local data is present."""
    roots = {root / name for name in ('data', 'models', 'results')}
    roots.update(runtime.parent / name for name in ('optuna', 'tensorboard'))
    outboxes = {runtime.parent / 'email_outbox'}
    logs = root / '.logs'
    if root.resolve() == ROOT:
        from src.shared.artifact_config import Config
        from src.proj import PATH

        roots.update((PATH.data, PATH.model, PATH.result, PATH.optuna, PATH.tsboard, Config.load().results))
        outboxes.add(PATH.email_outbox)
        logs = PATH.logs
    ignored_files = {root / 'results' / 'README.md', *(outbox / '.lock' for outbox in outboxes)}
    for directory in sorted(roots | outboxes):
        if payload := _first_payload(directory, ignored_files=ignored_files):
            break
    else:
        payload = _first_payload(logs, receipts_only=True)
    if payload is not None:
        raise MigrationError(
            f'Existing data without a version patch baseline: {payload}. '
            'Restore its original ledger or run python -m src.ops.version_patch '
            'init --baseline <data-version> before applying patches.'
        )
    return target


def _matches_success(patch: Patch, path: str, digest: str) -> bool:
    return path == patch.relative_path and digest == patch.digest


def inspect(root: Path, runtime: Path, db: sqlite3.Connection | None) -> MigrationStatus:
    target = code_version(root)
    baseline, applied = read_state(db) if db is not None else (None, None)
    current = applied if applied is not None else _fresh_baseline(root, runtime, target)
    return _inspect_catalog(target, baseline, current, discover(root, target), _attempts(db))


def _attempts(db: sqlite3.Connection | None) -> list[AttemptRecord]:
    if db is None:
        return []
    return [cast(AttemptRecord, dict(row)) for row in db.execute('SELECT * FROM attempts ORDER BY patch, attempt')]


def _inspect_catalog(target: str, baseline: str | None, current: str,
                     patches: dict[str, Patch], records: list[AttemptRecord]) -> MigrationStatus:
    if version_key(target) < version_key(current):
        raise MigrationError(f'Code version {target} is older than data version {current}')
    if baseline is None and records:
        raise MigrationError('Version patch attempts exist without a baseline; restore the ledger')
    latest = {row['patch']: row for row in records}
    for row in records:
        if row['status'] == 'success':
            patch = patches.get(row['patch'])
            release = version_key(row['patch'].split('/', 1)[0])
            # Missing retired scripts have no executable identity in this
            # release. Leave their attempt history in the original ledger.
            if patch is None and release < _FIRST_ACTIVE_PATCH_RELEASE <= version_key(target):
                continue
            recorded_path = row['path']
            if recorded_path.startswith(_LEGACY_PATCH_DIRECTORY + '/'):
                recorded_path = PATCH_DIRECTORY + recorded_path.removeprefix(_LEGACY_PATCH_DIRECTORY)
            if patch is None or not _matches_success(patch, recorded_path, row['digest']):
                raise MigrationError(f'Successful patch changed or disappeared: {row["patch"]}')
    pending = [patch for patch in patches.values() if version_key(baseline or current) < version_key(patch.version)
               and (patch.id not in latest or latest[patch.id]['status'] != 'success')]
    # Explicit model-test follow-ups can run on hosts that already completed /001.
    followups = {'0.7.14/002', '0.7.28/002', '0.7.28/003', '0.7.28/004'}
    if any(version_key(patch.version) <= version_key(current) and patch.id not in followups
           for patch in pending):
        raise MigrationError('A new patch was added to an already applied version')
    unfinished = [row for row in latest.values() if row['status'] != 'success']
    failed = unfinished[0] if unfinished else None
    if len(unfinished) > 1:
        raise MigrationError('More than one unfinished patch in the ledger')
    if failed and (not pending or pending[0].id != failed['patch']):
        raise MigrationError(f'Unfinished patch changed identity or order: {failed["patch"]}')
    return MigrationStatus(target=target, baseline=baseline, applied=current, pending=pending,
                           records=records, failed=failed,
                           ready=baseline is not None and target == current and not pending and failed is None)


def preview_pending(root: Path, runtime: Path, commit: str, target: str) -> MigrationStatus:
    """Plan against a pinned Git tree and a single read-only ledger snapshot."""
    with closing(connect(runtime, readonly=True)) as db:
        db.execute('PRAGMA busy_timeout=0')
        db.execute('BEGIN')
        baseline, current = read_state(db)
        if baseline is None or current is None:
            raise MigrationError('Version patch baseline is unavailable')
        records = _attempts(db)

    deadline = time.monotonic() + 3

    def read_object(*args: str) -> bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MigrationError('Remote patch catalog time budget exhausted')
        return git(root, *args, timeout=remaining)

    successful = {row['patch'] for row in records if row['status'] == 'success'}
    entries = read_object('ls-tree', '-rtz', commit, '--', PATCH_DIRECTORY)
    patches: dict[str, Patch] = {}
    manifests: dict[str, dict[str, int]] = {}
    names: dict[str, set[str]] = {}
    base = Path(PATCH_DIRECTORY)
    for entry in entries.split(b'\0'):
        if not entry:
            continue
        info, name = entry.split(b'\t', 1)
        path = Path(os.fsdecode(name))
        if path == base.parent:
            if not info.startswith(b'040000 tree '):
                raise MigrationError(f'Expected a committed patch parent directory: {path}')
            continue
        parts = path.relative_to(base).parts
        if not parts or (len(parts) == 1 and VERSION.fullmatch(parts[0])):
            if not info.startswith(b'040000 tree '):
                raise MigrationError(f'Expected a committed patch directory: {path}')
            continue
        release = parts[0]
        if len(parts) != 2 or not VERSION.fullmatch(release) or version_key(release) > version_key(target):
            continue
        if path.suffix != '.py' and path.name != 'timeouts.json':
            continue
        if not info.startswith((b'100644 blob ', b'100755 blob ')):
            raise MigrationError(f'Invalid committed patch entry: {path}')
        if path.name == 'timeouts.json':
            manifests[release] = _patch_timeouts(read_object('cat-file', 'blob', info.split()[2].decode()), str(path))
            continue
        match = FILENAME.fullmatch(path.name)
        if not match:
            raise MigrationError(f'Invalid committed patch entry: {path}')
        number = int(match[1])
        identity = f'{release}/{number:03d}'
        if identity in patches:
            raise MigrationError(f'Duplicate committed patch: {identity}')
        digest = hashlib.sha256(read_object('cat-file', 'blob', info.split()[2].decode())).hexdigest() if identity in successful else ''
        patches[identity] = Patch(identity, release, number, path.as_posix(), digest, DEFAULT_TIMEOUT)
        names.setdefault(release, set()).add(path.name)
    for release, timeouts in manifests.items():
        if timeouts.keys() - names.get(release, set()):
            raise MigrationError(f'Unknown patch in {PATCH_DIRECTORY}/{release}/timeouts.json')
    ordered = dict(sorted(patches.items(), key=lambda item: (version_key(item[1].version), item[1].number)))
    return _inspect_catalog(target, baseline, current, ordered, records)


def status(root: Path, runtime: Path, *, required: bool = True) -> MigrationStatus:
    """Read a consistent ledger snapshot without creating or modifying it."""
    if not required and not ledger_path(runtime).parent.exists():
        return inspect(root, runtime, None)
    with closing(connect(runtime, readonly=True)) as db:
        db.execute('BEGIN')
        return inspect(root, runtime, db)


def git(root: Path, *args: str, timeout: float = 15) -> bytes:
    return subprocess.check_output(['git', '-C', str(root), *args], timeout=timeout, stderr=subprocess.DEVNULL,
                                   env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))


def support_paths(folder: Path) -> list[Path]:
    directory = folder / 'support'
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise MigrationError(f'Expected a regular patch support directory: {directory}')
    paths = sorted(directory.glob('*.py'))
    for path in paths:
        if not path.stem.isidentifier() or path.is_symlink() or not path.is_file():
            raise MigrationError(f'Invalid patch support file: {path}')
    return paths


def committed_catalog(root: Path, commit: str, target: str) -> None:
    """Do not advance over a patch hidden by a working tree deletion."""
    entries = git(root, 'ls-tree', '-rz', commit, '--', VERSION_FILE, PATCH_DIRECTORY)
    tracked = set()
    expected = {VERSION_FILE}
    for entry in entries.split(b'\0'):
        if not entry:
            continue
        info, raw_name = entry.split(b'\t', 1)
        name = os.fsdecode(raw_name)
        relative = Path(name)
        if name != VERSION_FILE:
            parts = relative.parts
            entrypoint = len(parts) == 4 and (relative.suffix == '.py' or relative.name == 'timeouts.json')
            support = len(parts) == 5 and parts[3] == 'support' and relative.suffix == '.py'
            if (not (entrypoint or support) or not VERSION.fullmatch(parts[2])
                    or version_key(parts[2]) > version_key(target)):
                continue
        if not info.startswith((b'100644 blob ', b'100755 blob ')) or (root / name).is_symlink():
            raise MigrationError(f'Expected a regular committed file: {name}')
        # Admission also checks pending catalogs. Compare the Git blob ID from
        # ls-tree directly to avoid starting a Git process per patch per worker.
        oid = info.split()[2]
        content = (root / name).read_bytes()
        digest = hashlib.new('sha256' if len(oid) == 64 else 'sha1', f'blob {len(content)}\0'.encode())
        digest.update(content)
        if digest.hexdigest().encode() != oid:
            raise MigrationError(f'Patch input differs from committed source: {name}')
        tracked.add(name)
    for patch in discover(root, target).values():
        expected.add(patch.relative_path)
    base = root / PATCH_DIRECTORY
    if base.is_dir():
        for folder in base.iterdir():
            if not VERSION.fullmatch(folder.name) or version_key(folder.name) > version_key(target):
                continue
            manifest = folder / 'timeouts.json'
            if manifest.exists():
                expected.add(manifest.relative_to(root).as_posix())
            expected.update(path.relative_to(root).as_posix() for path in support_paths(folder))
    if tracked != expected:
        raise MigrationError('The migration catalog differs from the committed checkout')
