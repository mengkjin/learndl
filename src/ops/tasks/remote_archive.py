"""Receiver-side permanent archives and the remote log handoff."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from src.ops.artifact_exchange.share import TASK_LOGS, component
from src.shared.file_ops import fsync_dir, real_tree
from .remote_reader import RemoteCache, volume_segments
from .remote_transport import handoff_path
from .log_handoff import task_key

if TYPE_CHECKING:
    from src.shared.artifact_config import Config

__all__ = ['MANIFEST', 'ArchiveEntry', 'TaskArchive', 'receive_task_logs']

MANIFEST = 'manifest.json'
_SHA256 = re.compile('[0-9a-f]{64}')
_TERMINAL = {'complete', 'error', 'killed', 'paused', 'skipped'}
_SCHEMA = """
    CREATE TABLE IF NOT EXISTS task_archive (
        host_id TEXT NOT NULL, task_key TEXT NOT NULL, task_id TEXT NOT NULL, host TEXT NOT NULL,
        manifest_sha256 TEXT NOT NULL, filename TEXT NOT NULL, stamp TEXT NOT NULL,
        summary TEXT NOT NULL, PRIMARY KEY (host_id, task_key)
    )
"""


def _stamp(path):
    stat = path.stat()
    return f'{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}'


def _query_index(path, condition='', args=()):
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        try:
            return db.execute('SELECT host, manifest_sha256, filename, stamp, summary FROM task_archive '
                              + condition, args).fetchall()
        except sqlite3.OperationalError as exc:
            if str(exc) != 'no such table: task_archive':
                raise
            return []  # The first archive may have been interrupted before the index commit.


@dataclass(frozen=True)
class ArchiveEntry:
    host: str
    task: dict
    path: Path
    manifest_sha256: str
    stamp: str

    def available(self):
        try:
            return _stamp(real_tree(self.path)) == self.stamp
        except (OSError, ValueError):
            return False


class TaskArchive:
    def __init__(self, config: Config):
        self.root = config.results / 'external' / 'task_center'
        self.index = config.state / 'remote_monitor' / 'archive.sqlite3'
        self._snapshot = None

    def _directory(self, host):
        # Case-insensitive filesystems also need unique host directories.
        name = component(host)
        if name.lower() == 'artifact_exchange' or name != name.lower():
            name += '_' + task_key(host)[:10]
        return self.root / name

    def _entry(self, row):
        host, manifest_sha256, filename, stamp, summary = row
        return ArchiveEntry(host, json.loads(summary), self._directory(host) / filename, manifest_sha256, stamp)

    def entries(self) -> tuple[ArchiveEntry, ...]:
        try:
            stamp = _stamp(self.index)
        except FileNotFoundError:
            self._snapshot = None
            return ()
        if self._snapshot is None or self._snapshot[0] != stamp:
            self._snapshot = stamp, tuple(self._entry(row) for row in _query_index(self.index))
        return self._snapshot[1]

    def find(self, host_id: str, task_id: str | None = None, *, key: str | None = None) -> ArchiveEntry | None:
        if key is None:
            if task_id is None:
                raise TypeError('Task ID or key is required')
            key = task_key(task_id)
        if not self.index.is_file():
            return None
        rows = _query_index(self.index, 'WHERE host_id = ? AND task_key = ?', (host_id, key))
        return self._entry(rows[0]) if rows else None

    def store(self, host, task, directory, manifest_sha256):
        host_id, task_id = task_key(host), task['task_id']
        identity = task_key(task_id)
        old = self.find(host_id, task_id)
        if old and old.manifest_sha256 == manifest_sha256 and old.available():
            return old, False
        # Receiver-owned retention can be enabled after a legacy snapshot has already been saved.
        content = {name: value for name, value in task.items() if name not in {'cleanup', 'expires_at'}}
        encoded = json.dumps(content, ensure_ascii=False, sort_keys=True).encode()
        revision = hashlib.sha256(encoded).hexdigest()
        target = real_tree(self._directory(host) / f'{identity}-{revision}.zip')
        if not old or old.path != target or not old.available():
            _write_archive(target, directory, content, encoded)
            summary = _summary(target, content)
        else:
            summary = old.task
        entry = ArchiveEntry(host, summary, target, manifest_sha256, _stamp(target))
        real_tree(self.index.parent).mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.index)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute(_SCHEMA)
            db.execute('INSERT OR REPLACE INTO task_archive '
                       '(host_id, task_key, task_id, host, manifest_sha256, filename, stamp, summary) '
                       'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                       (host_id, identity, task_id, host, manifest_sha256, target.name, entry.stamp, json.dumps(summary)))
        fsync_dir(self.index.parent)
        return entry, True


class _AwaitingParts(ValueError):
    pass


def _checked_segments(task):
    ends = {}
    for history in [*task.get('previous', ()), task]:
        generation, offset = history['generation'], history['offset']
        if type(generation) is not int or type(offset) is not int or generation < 0 or offset < 0 or generation in ends:
            raise ValueError('Invalid remote log generation')
        ends[generation] = offset
    positions = dict.fromkeys(ends, 0)
    files = set()
    segments = volume_segments(task)
    for part in sorted(segments, key=lambda part: (part['generation'], part['start'])):
        name = part['file']
        generation, start, end = part['generation'], part['start'], part['end']
        if (not isinstance(name, str) or not re.fullmatch(r'[0-9A-Za-z-]+\.bin', name) or name in files
                or type(start) is not int or type(end) is not int or type(generation) is not int
                or generation not in ends or start != positions[generation] or not start < end <= ends[generation]):
            raise ValueError('Invalid remote log segment')
        positions[generation] = end
        files.add(name)
    if positions != ends:
        raise ValueError('Incomplete ranges in final remote log manifest')
    return segments


def _write_archive(target, directory, task, encoded):
    segments = _checked_segments(task)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.archive-') as work:
        temporary = Path(work) / 'task.zip'
        with ZipFile(temporary, 'x', compression=ZIP_DEFLATED, strict_timestamps=False) as archive:
            archive.writestr(MANIFEST, encoded)
            for segment in segments:
                name = segment['file']
                path = real_tree(directory / name)
                try:
                    stamp = _stamp(path)
                    archive.write(path, name)
                    after = _stamp(path)
                except FileNotFoundError as exc:
                    raise _AwaitingParts(f'Waiting for {name}') from exc
                if stamp != after or archive.getinfo(name).file_size != segment['end'] - segment['start']:
                    raise _AwaitingParts(f'Waiting for a complete {name}')
        with temporary.open('rb') as stream, ZipFile(stream) as archive:
            if archive.testzip() is not None or archive.read(MANIFEST) != encoded:
                raise ValueError('Task archive failed verification')
            os.fsync(stream.fileno())
        TASK_LOGS.install(temporary, target)


def _summary(archive, task):
    from . import training_evidence

    fields = {'task_id', 'script', 'cmd', 'status', 'start_time', 'end_time', 'key', 'phase', 'pid_alive', 'linked_ids', 'launch'}
    summary = {name: value for name, value in task.items() if name in fields}
    cache = RemoteCache()
    end = task['offset']
    production = training_evidence.is_production_update_script(task['script'])
    if production or training_evidence.is_schedule_script(task['script']):
        head = cache.text(archive, task, 0, min(end, training_evidence.HEAD_BYTES))
        tail = (cache.text(archive, task, max(0, end - training_evidence.TAIL_BYTES), end)
                if production or task['status'] == 'paused' else '')
        summary['training_evidence'] = training_evidence.log_evidence(head, tail, production=production)
    elif task['task_id'].startswith('managed:scheduler:') and not task.get('linked_ids') and (
            task.get('cmd') == 'watchdog / idle_worklist / scheduler'):
        prefix = cache.read(archive, task, 0, min(end, training_evidence.SCHEDULE_LOG_PREFIX_BYTES))
        child = training_evidence.captured_script(prefix or b'')
        if child:
            summary['linked_ids'] = [child]
    return summary


def _archive_task(store, root, packet, summary, now):
    task_id = summary['task_id']
    identity = task_key(task_id)
    directory = root / 'tasks' / identity
    expiry = summary.get('expires_at')
    if summary.get('cleanup') == TASK_LOGS.cleanup and (expiry is None or now < expiry):
        return None
    if summary.get('cleanup') == 'publisher_expiry':
        return None
    if packet['version'] == 1:
        encoded = json.dumps(summary, sort_keys=True).encode()
    else:
        encoded = real_tree(directory / MANIFEST).read_bytes()
    task = json.loads(encoded)
    if task['task_id'] != task_id or task['status'] != summary['status'] or not task.get('complete'):
        return None
    expiry = task.get('expires_at')
    if type(expiry) not in (int, float) or not math.isfinite(expiry):
        return None
    cleanup = task.get('cleanup')
    if cleanup == 'publisher_expiry' or (cleanup == TASK_LOGS.cleanup and now < expiry):
        return None
    digest = hashlib.sha256(encoded).hexdigest()
    entry, written = store.store(packet['host'], task, directory, digest)
    if cleanup == TASK_LOGS.cleanup and entry.available():
        receipt = root / handoff_path(identity, 'received')
        payload = {'manifest_sha256': digest}
        if TASK_LOGS.document(receipt) != payload:
            TASK_LOGS.publish_json(receipt, payload)
    if written:
        return dict(status='task_archived', host=entry.host, task=task_id, target=str(entry.path))
    return None


def _clean_released(store, root, host, tasks):
    for path in sorted((root / 'handoff').glob('*.released.json')):
        identity = path.name.partition('.')[0]
        if not _SHA256.fullmatch(identity) or identity in tasks:
            continue
        release = TASK_LOGS.document(path)
        if not release or not _SHA256.fullmatch(str(release.get('manifest_sha256'))):
            continue
        digest = release['manifest_sha256']
        directory = root / 'tasks' / identity
        entry = store.find(root.name, key=identity)
        saved = entry and entry.manifest_sha256 == digest and entry.available()
        try:
            manifest = real_tree(directory / MANIFEST).read_bytes()
        except FileNotFoundError:
            if not saved:
                continue
        else:
            if hashlib.sha256(manifest).hexdigest() != digest:
                continue
            if not saved:
                task = json.loads(manifest)
                if task_key(task['task_id']) != identity:
                    continue
                try:
                    entry, _ = store.store(host, task, directory, digest)
                except _AwaitingParts:
                    continue
        for item in (directory, root / handoff_path(identity, 'received'), path):
            TASK_LOGS.remove(item, after='receiver_archive')
        yield dict(status='task_released', host=entry.host, task=entry.task['task_id'])


def receive_task_logs(config, *, now=None):
    """Run after packet reception under the existing receiver lock."""
    now = time() if now is None else now
    store = TaskArchive(config)
    for path in sorted(TASK_LOGS.root(config.shared_root).glob('*/index.json')):
        packet = TASK_LOGS.document(path)
        if not packet or packet.get('version') not in (1, 2):
            continue
        host, tasks = packet.get('host'), packet.get('tasks')
        if not isinstance(host, str) or task_key(host) != path.parent.name or not isinstance(tasks, list):
            continue
        if any(not isinstance(task, dict) or not isinstance(task.get('task_id'), str) for task in tasks):
            continue
        for task in tasks:
            if task.get('status') not in _TERMINAL:
                continue
            try:
                result = _archive_task(store, path.parent, packet, task, now)
                if result:
                    yield result
            except (FileNotFoundError, _AwaitingParts):
                continue  # Syncthing may deliver the index before the manifest or volumes.
            except (OSError, ValueError, BadZipFile, KeyError, TypeError, sqlite3.Error) as exc:
                yield dict(status='failed', host=host, task=task['task_id'], error=str(exc))
        try:
            yield from _clean_released(store, path.parent, host, {task_key(task['task_id']) for task in tasks})
        except (OSError, ValueError, BadZipFile, KeyError, TypeError, sqlite3.Error) as exc:
            yield dict(status='failed', host=host, error=str(exc))
