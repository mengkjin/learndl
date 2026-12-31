"""Durable scan, packing and cloud commit state for the installed worker."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
from subprocess import TimeoutExpired
import time
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from .capture import Changed, DATA_ARCHIVE, MAX_BYTES, PART, capture, excluded, group, model_base, model_node, node_manifest, open_source, quiet_model, source_fingerprint, source_io
from .remote import Baidu, RemoteError, atomic_json, digest, sync_dir

__all__ = ['Worker', 'weekly_slot', 'safe_key', 'NODE_LIMIT', 'SCHEMA', 'PackingStopped']

SCHEMA = """
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS directories (path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS inventory (path TEXT PRIMARY KEY, bucket TEXT, fp TEXT, seen TEXT NOT NULL,
    offset INTEGER NOT NULL DEFAULT 0, retry REAL NOT NULL DEFAULT 0, problem TEXT);
CREATE INDEX IF NOT EXISTS inventory_queue ON inventory(seen, bucket, path);
CREATE TABLE IF NOT EXISTS head (path TEXT PRIMARY KEY, fp TEXT NOT NULL, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (path TEXT, fp TEXT, offset INTEGER, record TEXT,
    PRIMARY KEY(path, fp, offset));
CREATE TABLE IF NOT EXISTS packages (name TEXT PRIMARY KEY, payload TEXT NOT NULL, fsid INTEGER);
CREATE TABLE IF NOT EXISTS gaps (path TEXT PRIMARY KEY, reason TEXT NOT NULL);
"""


class PackingStopped(RuntimeError):
    """Finish with the complete packages already on disk."""


NODE_LIMIT = 2 * 1024**3
# An older worker may already have inventoried these paths. Keep sealed batches intact.
_ARCHIVE_KEYS = (DATA_ARCHIVE, DATA_ARCHIVE + '/*')


def safe_key(key: str) -> PurePosixPath:
    value = PurePosixPath(key)
    if (value.is_absolute() or len(value.parts) < 2 or value.parts[0] not in {'models', 'data'}
            or '..' in value.parts or str(value) != key or '\\' in key or '\x00' in key):
        raise ValueError('Invalid backup member path')
    return value


def weekly_slot(now: float) -> str:
    current = datetime.fromtimestamp(now, ZoneInfo('Asia/Shanghai'))
    sunday = (current - timedelta(days=(current.weekday() + 1) % 7)).replace(hour=3, minute=0, second=0, microsecond=0)
    if sunday > current:
        sunday -= timedelta(days=7)
    return sunday.date().isoformat()


class Worker:
    """One writer per service, with idempotent remote operations."""

    def __init__(self, config: dict, cloud: Baidu):
        self.cloud = cloud
        self.config = config
        self.state = Path(config['state'])
        self.spool = self.state / 'spool'
        self.spool.mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.state / 'catalog.sqlite')
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript(SCHEMA)
        self.roots = {k: Path(config[k]).resolve() for k in ('data', 'models')}

    def get(self, key: str, default: Any = None) -> Any:
        row = self.db.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key: str, value: Any) -> None:
        self.db.execute('INSERT OR REPLACE INTO state VALUES (?,?)', (key, json.dumps(value)))

    def source(self, name: str) -> Path:
        path = safe_key(name)
        return self.roots[path.parts[0]].joinpath(*path.parts[1:])

    def status(self) -> dict:
        counts = self.db.execute('SELECT count(*), sum(fsid IS NOT NULL) FROM packages').fetchone()
        package_bytes = sum((self.spool / row[0]).stat().st_size for row in self.db.execute('SELECT name FROM packages'))
        queued = self.db.execute("""
            SELECT count(*) FROM inventory i LEFT JOIN head h ON i.path=h.path AND i.fp=h.fp
            WHERE i.seen=? AND h.path IS NULL
              AND i.path<>? AND i.path NOT GLOB ?
            """, (self.get('scan'), *_ARCHIVE_KEYS)).fetchone()[0]
        now = datetime.now(ZoneInfo('Asia/Shanghai'))
        next_scan = (datetime.fromisoformat(weekly_slot(now.timestamp())).replace(
            hour=3, tzinfo=now.tzinfo) + timedelta(days=7)).isoformat()
        return {'phase': self.get('phase', 'initial'), 'scan': self.get('scan'), 'last_commit': self.get('commit'),
                'last_week': self.get('week'), 'packs': counts[0], 'uploaded': counts[1] or 0,
                'spool_bytes': package_bytes, 'disk_free_bytes': shutil.disk_usage(self.spool).free,
                'next_weekly_scan': next_scan, 'queued': queued,
                'gaps': self.db.execute('SELECT count(*) FROM gaps').fetchone()[0],
                'gap_examples': [dict(row) for row in self.db.execute('SELECT * FROM gaps LIMIT 20')]}

    def check_read(self) -> None:
        runtime = Path(self.config['runtime'])
        transaction = runtime / 'scheduling' / 'transaction.json'
        if transaction.exists() and json.loads(transaction.read_text())['phase'] != 'complete':
            raise PackingStopped('Scheduling installation is in progress')
        for name in ('version_patch', 'version_autofix'):
            ledger = runtime / name / 'ledger.sqlite'
            if ledger.exists():
                with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True, timeout=0.2)) as db:
                    patch = db.execute('SELECT status, patch FROM attempts ORDER BY started DESC LIMIT 1').fetchone()
                    applied = db.execute('SELECT applied FROM state WHERE id=1').fetchone()
                    if patch and (patch[0] != 'success' or not applied or not applied[0] or
                                  tuple(map(int, patch[1].split('/')[0].split('.'))) > tuple(map(int, applied[0].split('.')))):
                        raise PackingStopped('Version patch is running or requires recovery')

    def start(self, kind: str, slot: str) -> None:
        with self.db:
            self.set('scan', uuid4().hex)
            if self.get('rollback_generation') != self.config.get('rollback_generation'):
                self.set('runtime_base_point', None)
            self.set('rollback_generation', self.config.get('rollback_generation'))
            self.set('kind', kind)
            self.set('slot', slot)
            self.set('phase', 'scan')
            self.set('scan_errors', [])
            self.db.execute('DELETE FROM directories')
            self.db.executemany('INSERT INTO directories VALUES (?)', [('data',), ('models',)])
            self.db.execute('DELETE FROM gaps')

    def scan(self, deadline: float) -> None:
        scan = self.get('scan')
        while time.monotonic() < deadline:
            self.check_read()
            row = self.db.execute('SELECT path FROM directories ORDER BY path LIMIT 1').fetchone()
            if row is None:
                with self.db:
                    self.prepare_node_deletions(scan)
                    self.set('phase', 'pack')
                return
            key = row[0]
            if excluded(key):
                with self.db:
                    self.db.execute('DELETE FROM directories WHERE path=?', (key,))
                continue
            directory = self.source(key) if '/' in key else self.roots[key]
            try:
                if not stat.S_ISDIR(directory.lstat().st_mode):
                    raise NotADirectoryError(str(directory))
                if key in self.roots:
                    root_status = directory.stat()
                    identity = [root_status.st_dev, root_status.st_ino]
                    fingerprints = self.get('roots', {})
                    if key in fingerprints and fingerprints[key] != identity:
                        raise OSError('Backup root changed identity')
                    with self.db:
                        self.set('roots', fingerprints | {key: identity})
                if key.startswith('models/') and model_base(key) == key and key.count('/') == 2 and not quiet_model(directory):
                    raise OSError('Model writer active')
                with self.db, os.scandir(directory) as entries:
                    before = directory.lstat()
                    for item in entries:
                        name = f'{key}/{item.name}'
                        selection = self.config.get('only', [])
                        if selection and not any(name == p or name.startswith(p + '/') or p.startswith(name + '/')
                                                 for p in selection):
                            continue
                        if excluded(name):
                            if item.name == 'snapshot' and key.startswith('models/'):
                                for child in Path(item.path).iterdir() if item.is_dir(follow_symlinks=False) else ():
                                    if child.name in ('model_manifest.json', 'evaluation_manifest.json') or child.name.startswith('schedule_before_'):
                                        self.gap(f'{name}/{child.name}', 'Excluded legacy model metadata; migrate it before production')
                            continue
                        fp = source_fingerprint(Path(item.path), item.stat(follow_symlinks=False))
                        if stat.S_ISDIR(fp[5]):
                            self.db.execute('INSERT OR IGNORE INTO directories VALUES (?)', (name,))
                        elif stat.S_ISREG(fp[5]):
                            bucket = group(name)
                            month = self.config.get('month')
                            if month and name.startswith('data/') and not bucket.endswith('/' + month):
                                continue
                            self.db.execute("""
                                INSERT INTO inventory(path,bucket,fp,seen) VALUES (?,?,?,?)
                                ON CONFLICT(path) DO UPDATE SET bucket=excluded.bucket,fp=excluded.fp,
                                  seen=excluded.seen,offset=CASE WHEN inventory.fp=excluded.fp
                                      THEN inventory.offset ELSE 0 END,retry=0,problem=NULL
                                """, (name, bucket, json.dumps(fp), scan))
                    after = directory.lstat()
                    if ((before.st_dev, before.st_ino, before.st_ctime_ns, before.st_mtime_ns) !=
                            (after.st_dev, after.st_ino, after.st_ctime_ns, after.st_mtime_ns)):
                        raise OSError('Directory changed during scan')
                    self.db.execute('DELETE FROM directories WHERE path=?', (key,))
            except OSError:
                with self.db:
                    self.set('scan_errors', [*self.get('scan_errors'), key])
                    self.gap(key, 'Directory unavailable during scan')
                    self.db.execute('DELETE FROM directories WHERE path=?', (key,))

    def prepare_node_deletions(self, scan: str) -> None:
        """Revalidate surviving members or confirm retirement before changing a cloud node."""
        retired = []
        missing = self.db.execute("""
            SELECT h.path FROM head h LEFT JOIN inventory i ON i.path=h.path AND i.seen=?
            WHERE i.path IS NULL AND h.path LIKE 'models/%'""", (scan,))
        nodes: set[str] = set()
        for path, in missing:
            if model_node(path):
                nodes.add(group(path))
                self.gap(path, 'Missing member awaiting verified model node or retirement')
        errors = self.get('scan_errors', [])
        for node in sorted(nodes):
            if any(node == p or node.startswith(p + '/') or p.startswith(node + '/') for p in errors):
                self.gap(node, 'Incomplete model directory scan')
                continue
            updated = self.db.execute("UPDATE inventory SET offset=0,problem='Revalidate node' WHERE seen=? AND bucket=?",
                                      (scan, node))
            if updated.rowcount:
                continue
            model = self.source(model_base(node))
            try:
                try:
                    model.lstat()
                except FileNotFoundError:
                    retired.append(node)
                    continue
                identity = ':'.join(PurePosixPath(node).parts[4:7])
                if quiet_model(model) and identity not in node_manifest(node, self.source) and quiet_model(model):
                    retired.append(node)
                else:
                    self.gap(node, 'Missing model node still registered or model writer active')
            except (Changed, OSError):
                self.gap(node, 'Model retirement could not be verified')
        self.set('retired_nodes', retired)

    def gap(self, key: str, reason: str) -> None:
        self.db.execute('INSERT OR REPLACE INTO gaps VALUES (?,?)', (key, reason))

    def defer(self, key: str, reason: str) -> None:
        with self.db:
            self.gap(key, reason)
            self.db.execute('UPDATE inventory SET retry=?,problem=? WHERE path=?', (time.time() + 300, reason, key))

    def candidates(self) -> list[sqlite3.Row]:
        return self.db.execute("""
            SELECT i.* FROM inventory i LEFT JOIN head h ON i.path=h.path AND i.fp=h.fp
            WHERE i.seen=? AND i.retry<=? AND (h.path IS NULL OR i.problem='Revalidate node')
            AND i.path<>? AND i.path NOT GLOB ?
            AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.path=i.path AND c.fp=i.fp AND c.offset=i.offset)
            ORDER BY i.bucket,i.path LIMIT 10000
            """, (self.get('scan'), time.time(), *_ARCHIVE_KEYS)).fetchall()

    def pack(self, deadline: float) -> None:
        packages = self.db.execute('SELECT name FROM packages ORDER BY rowid').fetchall()
        tracked = {row[0] for row in packages}
        for entry in self.spool.iterdir():
            if entry.name not in tracked and (entry.suffix in {'.zip', '.tmp', '.json', '.new', '.gz'}):
                entry.unlink()
        used = sum((self.spool / name).stat().st_size for name in tracked)
        ready = self.candidates()
        # Within this call, a sealed package is immediately durable. Mark its
        # members reserved to keep a restart from recapturing them.
        while ready and len(tracked) < 100 and time.monotonic() < deadline:
            if min(MAX_BYTES - used, shutil.disk_usage(self.spool).free - self.config['reserve_bytes']) < PART + 4 * 1024**2:
                if not tracked:
                    raise PackingStopped('Insufficient staging space or business disk reserve')
                break
            try:
                self.check_read()
                first = ready[0]
                node = model_node(first['path'])
                bucket_rows = ready
                budget = PART
                if first['path'].startswith('models/'):
                    model = self.source(model_base(first['path']))
                    with source_io(first['path']):
                        quiet = quiet_model(model)
                    if not quiet:
                        for row in ready:
                            if row['bucket'] == first['bucket']:
                                self.defer(row['path'], 'Model writer active')
                        ready = self.candidates()
                        continue
                if node:
                    bucket_rows = self.db.execute('SELECT * FROM inventory WHERE seen=? AND bucket=? ORDER BY path',
                                                  (self.get('scan'), first['bucket'])).fetchall()
                    if self.db.execute('SELECT 1 FROM gaps WHERE path=?', (first['bucket'],)).fetchone():
                        for row in bucket_rows:
                            self.defer(row['path'], 'Incomplete model directory scan')
                        ready = self.candidates()
                        continue
                    node_bytes = sum(json.loads(row['fp'])[2] for row in bucket_rows)
                    if node_bytes > NODE_LIMIT:
                        for row in bucket_rows:
                            self.defer(row['path'], 'Model node exceeds one archive package')
                        ready = self.candidates()
                        continue
                    if min(MAX_BYTES - used, shutil.disk_usage(self.spool).free - self.config['reserve_bytes']) < node_bytes + 4 * 1024**2:
                        if tracked:
                            break
                        raise PackingStopped('Insufficient space for the complete model node')
                    budget = max(PART, node_bytes)
                members: list[dict] = []
                blocked = False
                for row in bucket_rows:
                    if row['bucket'] != first['bucket'] or (not node and len(members) >= 4096):
                        break
                    fp = json.loads(row['fp'])
                    start = 0 if node else row['offset']
                    length = fp[2] if node else min(fp[2] - start, PART)
                    is_sqlite = self.source(row['path']).suffix.lower() in {'.sqlite', '.sqlite3', '.db'}
                    if length > budget or (not node and members and (start or length < fp[2] or is_sqlite)):
                        break
                    if is_sqlite:
                        with source_io(row['path']), open_source(self.source(row['path'])) as input_file:
                            is_sqlite = input_file.read(16) == b'SQLite format 3\x00'
                        if is_sqlite and fp[2] > PART // 2:
                            for affected in bucket_rows if node else [row]:
                                self.defer(affected['path'], 'SQLite snapshot exceeds bounded capture size')
                            if node:
                                members.clear()
                            blocked = True
                            break
                    members.append({'path': row['path'], 'offset': start, 'length': length,
                                    'fingerprint': fp, 'sqlite': is_sqlite})
                    budget -= length
                    if not node and (is_sqlite or length < fp[2] or start):
                        break
                if blocked and not members:
                    ready = self.candidates()
                    continue
                temporary = self.spool / 'capture.tmp'

                def check() -> None:
                    if time.monotonic() >= deadline:
                        raise PackingStopped('Packing deadline reached')
                    if (shutil.disk_usage(self.spool).free < self.config['reserve_bytes']
                            or used + sum(p.stat().st_size for p in self.spool.glob('*.tmp')) > MAX_BYTES):
                        raise PackingStopped('Staging space limit reached')

                try:
                    versions = capture(temporary, members, self.source, check)
                    for version in versions:
                        if version['file_sha256'] or version['sqlite']:
                            continue
                        prior = self.db.execute('SELECT record FROM chunks WHERE path=? AND fp=? '
                                                'AND offset<? ORDER BY offset DESC LIMIT 1',
                                                (version['path'], json.dumps(version['fingerprint']), version['offset'])).fetchone()
                        previous_hash = json.loads(prior[0])['hash_state'] if prior else ''
                        try:
                            result = self.cloud.rpc('hash', local=str(temporary), member=version['member'],
                                                    size=version['length'], hash=previous_hash,
                                                    timeout=max(0.1, min(35, deadline - time.monotonic())))
                        except TimeoutExpired as exc:
                            raise PackingStopped('Packing deadline or hash timeout reached') from exc
                        version['hash_state'] = result['state']
                        if version['offset'] + version['length'] == version['fingerprint'][2]:
                            version['file_sha256'] = result['sha256']
                    check()
                    self.check_read()
                    if first['path'].startswith('models/'):
                        with source_io(first['path']):
                            if not quiet_model(self.source(model_base(first['path']))):
                                raise Changed(first['path'])
                    if temporary.stat().st_size + used > MAX_BYTES:
                        raise PackingStopped('Staging space limit reached')
                    with temporary.open('rb') as stream:
                        os.fsync(stream.fileno())
                    name = digest(temporary) + '.zip'
                    temporary.replace(self.spool / name)
                    sync_dir(self.spool)
                    with self.db:
                        if name in tracked:
                            previous = self.db.execute('SELECT payload FROM packages WHERE name=?', (name,)).fetchone()
                            versions = json.loads(previous[0]) + versions
                        self.db.execute('INSERT OR REPLACE INTO packages(name,payload) VALUES (?,?)', (name, json.dumps(versions)))
                        self.db.executemany('INSERT OR IGNORE INTO chunks VALUES (?,?,?,?)',
                                            [(m['path'], json.dumps(m['fingerprint']), m['offset'], '')
                                             for m in versions])
                    if name not in tracked:
                        tracked.add(name)
                        used += (self.spool / name).stat().st_size
                finally:
                    temporary.unlink(missing_ok=True)
            except Changed as exc:
                affected = [row['path'] for row in bucket_rows if row['bucket'] == first['bucket']] if node else [exc.path]
                reason = ('Source unavailable during capture' if isinstance(exc.__cause__, (OSError, sqlite3.Error))
                          else 'Source changed during capture or model provenance did not match')
                for path in affected:
                    self.defer(path, reason)
            except PackingStopped:
                if not tracked:
                    raise
                break
            ready = self.candidates()

    def remote_setup(self) -> None:
        credential = self.remote_status
        root = self.cloud.root
        quota = self.cloud.rpc('quota')
        credential['remote_free_bytes'] = quota['total'] - quota['used']
        for child in ('objects', 'manifests', 'commits'):
            self.cloud.mkdir(root + '/' + child)

    def object_path(self, name: str) -> str:
        return f'{self.cloud.root}/objects/{name[:2]}/{name}'

    def transfers(self) -> None:
        rows = self.db.execute('SELECT * FROM packages ORDER BY name').fetchall()
        if not rows:
            return
        for prefix in sorted({row['name'][:2] for row in rows if row['fsid'] is None}):
            self.cloud.mkdir(f'{self.cloud.root}/objects/{prefix}')
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = [(row['name'], pool.submit(self.cloud.upload, self.spool / row['name'], self.object_path(row['name'])))
                       for row in rows if row['fsid'] is None]
            for name, future in pending:
                info = future.result()
                with self.db:
                    self.db.execute('UPDATE packages SET fsid=? WHERE name=?', (info['fs_id'], name))
        if pending:
            # The next service tick runs the independent metadata check.
            return
        metadata = self.cloud.rpc('meta', ids=[row['fsid'] for row in rows])
        by_id = {item['fs_id']: item for item in metadata['list']}
        for index, row in enumerate(rows):
            if row['fsid'] not in by_id:
                raise RemoteError('Uploaded object metadata is not visible yet')
            package = self.spool / row['name']
            if digest(package) != row['name'].removesuffix('.zip'):
                raise RemoteError('Local archive no longer matches its sealed checksum')
            self.cloud.verify(package, self.object_path(row['name']), by_id[row['fsid']], readback=index == 0)
        self.submit(rows)

    def publish(self, local: Path, subtree: str, name: str) -> dict:
        remote = f'{self.cloud.root}/{subtree}/{name}'
        info = self.cloud.upload(local, remote)
        self.cloud.verify(local, remote, info, readback=True)
        return {'path': remote, 'fs_id': info['fs_id'], 'sha256': digest(local), 'bytes': local.stat().st_size}

    def submit(self, rows: list[sqlite3.Row], *, final: bool = False) -> None:
        batch = self.get('pending')
        if batch is None:
            batch = {'seq': self.get('seq', 0) + 1, 'id': uuid4().hex, 'created_ns': time.time_ns()}
            with self.db:
                self.set('pending', batch)
                if final:
                    # Keep the exact manifest of pre-upgrade pending transactions on retry.
                    self.set('archive_exclusion_batch', batch['id'])
        exclude_archive = final and self.get('archive_exclusion_batch') == batch['id']
        document = self.spool / 'manifest.json.gz'
        marker = self.spool / 'commit.json'
        changes: dict[str, dict] = {}
        offsets: dict[str, int] = {}
        chunk_updates = []
        for row in rows:
            for entry in json.loads(row['payload']):
                key = entry['path']
                fp = json.dumps(entry['fingerprint'])
                part = entry | {'object': self.object_path(row['name']), 'fs_id': row['fsid'],
                                'object_bytes': (self.spool / row['name']).stat().st_size,
                                'object_sha256': row['name'].removesuffix('.zip')}
                chunk_updates.append((key, fp, entry['offset'], json.dumps(part)))
                parts = [json.loads(previous[0]) for previous in self.db.execute(
                    "SELECT record FROM chunks WHERE path=? AND fp=? AND record<>'' ORDER BY offset", (key, fp))]
                parts.append(part)
                end = entry['offset'] + entry['length']
                offsets[key] = end
                if end >= entry['fingerprint'][2]:
                    changes[key] = {'fingerprint': entry['fingerprint'], 'file_sha256': entry['file_sha256'],
                                    'parts': [{k: v for k, v in item.items() if k != 'hash_state'} for item in parts]}
        errors = self.get('scan_errors', [])
        scan = self.get('scan')
        deletions: list[str] = []
        for node in sorted({group(key) for key in changes if model_node(key)}):
            # Every member was captured and manifest-verified in the same sealed package.
            # '/' immediately precedes '0' in the SQLite binary collation.
            prior = self.db.execute('SELECT path FROM head WHERE path>=? AND path<? ORDER BY path',
                                    (node + '/', node + '0'))
            deletions.extend(key for key, in prior if key not in changes)
        if final and self.get('kind') != 'baseline':
            retired = set(self.get('retired_nodes', []))
            deletions = [row[0] for row in self.db.execute("""
                SELECT h.path FROM head h LEFT JOIN inventory i ON i.path=h.path AND i.seen=?
                WHERE i.path IS NULL ORDER BY h.path""", (scan,))
                if (not model_node(row[0]) or group(row[0]) in retired)
                and not any(row[0] == p or row[0].startswith(p + '/') for p in errors)]
        gaps = dict(self.db.execute('SELECT path,reason FROM gaps ORDER BY path'))
        if exclude_archive:
            archived = self.db.execute('SELECT path FROM head WHERE path=? OR path GLOB ?', _ARCHIVE_KEYS)
            deletions = sorted(set(deletions).union(row[0] for row in archived))
            gaps = {key: reason for key, reason in gaps.items()
                    if key != DATA_ARCHIVE and not key.startswith(DATA_ARCHIVE + '/')}
        for path in changes:
            gaps.pop(path, None)
        for path in deletions:
            gaps.pop(path, None)
        body = {'format': 1, 'batch': batch, 'scan': scan,
                'complete_scan': final, 'files': changes, 'deleted': deletions, 'gaps': gaps}
        if final:
            removed = set(deletions)
            body.pop('files')
            full_index = ((row[0], row[1]) for row in self.db.execute('SELECT path,record FROM head ORDER BY path')
                          if row[0] not in removed)
        else:
            full_index = None
        # Serialize the exact intent before any publish. Crash retries must
        # send the same bytes even if live source files have since changed.
        atomic_json(document, body, compress=True, files=full_index)
        ref = self.publish(document, 'manifests', f'{batch["id"]}.json.gz')
        ref['encoding'] = 'gzip'
        atomic_json(marker, {'format': 1, 'batch': batch, 'manifest': ref})
        self.publish(marker, 'commits', f'{batch["seq"]:016d}-{batch["id"]}.json')
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO chunks VALUES (?,?,?,?)', chunk_updates)
            for key, end in offsets.items():
                self.db.execute('UPDATE inventory SET offset=?,problem=NULL WHERE path=?', (end, key))
            for key, value in changes.items():
                self.db.execute('INSERT OR REPLACE INTO head VALUES (?,?,?)',
                                (key, json.dumps(value['fingerprint']), json.dumps(value)))
                self.db.execute('DELETE FROM chunks WHERE path=?', (key,))
                self.db.execute('DELETE FROM gaps WHERE path=?', (key,))
            for key in deletions:
                self.db.execute('DELETE FROM head WHERE path=?', (key,))
                self.db.execute('DELETE FROM gaps WHERE path=?', (key,))
            self.set('seq', batch['seq'])
            self.set('commit', batch)
            self.set('pending', None)
            self.db.execute('DELETE FROM packages')
            if exclude_archive:
                self.db.execute('DELETE FROM gaps WHERE path=? OR path GLOB ?', _ARCHIVE_KEYS)
                self.db.execute('DELETE FROM inventory WHERE path=? OR path GLOB ?', _ARCHIVE_KEYS)
            if final:
                self.set('runtime_base_point', {'sequence': batch['seq'], 'batch_id': batch['id'],
                                                'manifest_sha256': ref['sha256']})
                current = self.get('kind')
                self.set('phase', 'catchup' if current == 'baseline' else 'idle')
                if current in ('weekly', 'catchup'):
                    self.set('week', self.get('slot'))
                self.set('retry_scan_at', time.time() + 600 if self.db.execute(
                    "SELECT 1 FROM gaps WHERE reason NOT LIKE 'Excluded%' LIMIT 1").fetchone() else None)
                self.db.execute('DELETE FROM inventory WHERE seen<>?', (scan,))
                self.db.execute('DELETE FROM chunks WHERE NOT EXISTS (SELECT 1 FROM inventory i WHERE i.path=chunks.path AND i.fp=chunks.fp)')
        for row in rows:
            (self.spool / row['name']).unlink(missing_ok=True)
        document.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)

    def tick(self) -> None:
        now = time.time()
        root = self.cloud.root
        scope = {'target': root, 'sources': {key: str(path) for key, path in self.roots.items()},
                 'only': sorted(set(self.config.get('only', []))), 'month': self.config.get('month')}
        previous = self.get('scope')
        if previous != scope:
            if previous is not None or self.get('scan') is not None:
                raise RemoteError('Backup catalog scope changed; restore the original settings or use a fresh catalog and target')
            with self.db:
                self.set('scope', scope)
        credential = self.cloud.rpc('credential')
        permissions = credential.get('paths')
        if permissions is None:
            # Directory OAuth can omit authorized_paths. Probe the configured
            # existing directory before creating any objects on the first run.
            if self.get('phase', 'initial') == 'initial':
                parent = str(PurePosixPath(root).parent) if self.config.get('only') else root
                next(iter(self.cloud.items(parent)), None)
        elif not any(root == permission or root.startswith(permission.rstrip('/') + '/')
                     for permission in permissions):
            raise RemoteError('Backup directory is outside the authorized paths')
        self.remote_status = {'credential_expires': credential['expires']}
        if self.db.execute('SELECT 1 FROM packages LIMIT 1').fetchone():
            self.remote_setup()
            self.transfers()
            return
        if self.get('pending') is not None:
            # A final manifest may already be visible. Complete that exact
            # transaction before retrying deferred source files.
            self.remote_setup()
            self.submit([], final=True)
            return
        phase = self.get('phase', 'initial')
        slot = weekly_slot(now)
        if phase == 'initial':
            if self.config.get('only'):
                self.cloud.mkdir(root)
            self.remote_setup()
            if self.get('seq', 0) == 0 and next(self.cloud.items(self.cloud.root + '/commits'), None):
                raise RemoteError('Existing cloud history requires the original catalog or a new target')
            self.start('baseline', slot)
        elif self.get('rollback_generation') != self.config.get('rollback_generation'):
            # Sealed transactions above finish under their original identities. Never
            # use an inventory spanning a rollback to finalize a new recovery point.
            self.start('catchup', slot)
        elif phase == 'catchup':
            self.start('catchup', slot)
        elif phase == 'idle':
            if self.get('week') == slot:
                retry = self.get('retry_scan_at')
                if retry is None or retry > now:
                    return
                self.start('retry', slot)
            else:
                self.start('weekly', slot)
        if self.get('phase') == 'scan':
            self.scan(time.monotonic() + 60)
            return
        self.remote_setup()
        self.pack(time.monotonic() + 1800)
        if self.db.execute('SELECT 1 FROM packages LIMIT 1').fetchone():
            self.transfers()
        elif not self.candidates():
            self.submit([], final=True)
