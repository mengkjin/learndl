"""Immutable, checked filesystem delivery; importing this module has no project side effects."""
from __future__ import annotations
import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import stat
import tempfile
import time
import unicodedata
import uuid
import zipfile
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from src.shared.file_ops import atomic_json, fsync_dir, real_tree
from .share import PACKAGES, TASK_LOGS

__all__ = [
    'MAX_BYTES',
    'MAX_FILES',
    'CATEGORIES',
    'ROOT',
    'DEFAULT_CONFIG',
    'atomic_json',
    'fsync_dir',
    'digest',
    'safe_path',
    'slug',
    'real_tree',
    'Config',
    'sandboxed',
    'locked',
    'ArtifactSpec',
    'valid_category',
    'component',
    'route',
    'checked_entries',
    'publish_artifacts',
    'send_prepared',
    'retry',
    'category_root',
    'archive_target',
    'archived_batches',
    'received_batches',
    'experiment_members',
    'received_member',
    'receive',
]

MAX_BYTES = 4 * 1024**3
MAX_FILES = 50000
CATEGORIES = {'model_training', 'model_compare', 'factor_sequence', 'rl', 'custom', 'storage', 'data_quality'}
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / '.local_resources/artifact_exchange/config.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(value):
    p = PurePosixPath(value)
    if (not value or p.is_absolute() or '..' in p.parts or '.' in value.split('/')
            or any(c in value for c in '\\:\x00') or any(ord(c) < 32 for c in value)
            or p.as_posix() != value):
        raise ValueError(f'Unsafe relative path: {value!r}')
    return p


def slug(value):
    return re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(value)).strip('._-')[:64] or 'unnamed'


@dataclass
class Config:
    enabled: bool = False
    role: str = 'receiver'
    shared_root: Path = Path.home() / 'workspace/Syncthing'
    state: Path = ROOT / '.local_resources/artifact_exchange'
    results: Path = ROOT / 'results'
    max_bytes: int = MAX_BYTES
    max_files: int = MAX_FILES
    source_host: str = field(default_factory=socket.gethostname)
    production_root: Path | None = None
    task_log_cleanup: str = TASK_LOGS.cleanup
    trading_ports_mail_dir: Path | None = None
    trading_ports_mail_host: str = ''
    trading_ports_mail_since: str = ''

    def __post_init__(self):
        paths = ('shared_root', 'state', 'results')
        if self.production_root is not None:
            paths += ('production_root',)
        if self.trading_ports_mail_dir is not None:
            paths += ('trading_ports_mail_dir',)
        for name in paths:
            p = Path(os.path.expandvars(os.path.expanduser(str(getattr(self, name)))))
            if not p.is_absolute():
                raise ValueError(f'{name} must be absolute')
            setattr(self, name, real_tree(p))
        if self.role not in ('publisher', 'receiver') or self.max_bytes <= 0 or self.max_files <= 0:
            raise ValueError('Invalid role or limits')
        if self.task_log_cleanup not in ('receiver_archive', 'publisher_expiry'):
            raise ValueError('Invalid task log cleanup policy')
        for p in (self.state, self.results, self.production_root):
            if p is None:
                continue
            if p.is_relative_to(self.shared_root) or self.shared_root.is_relative_to(p):
                raise ValueError('Shared and private paths must not overlap')
        target = self.trading_ports_mail_dir
        if target is not None:
            if self.role != 'receiver' or not self.trading_ports_mail_host:
                raise ValueError('Trading ports mail delivery requires a receiver and a source host')
            if self.trading_ports_mail_since:
                if not re.fullmatch(r'[0-9]{8}', self.trading_ports_mail_since):
                    raise ValueError('trading_ports_mail_since must be YYYYMMDD')
                datetime.strptime(self.trading_ports_mail_since, '%Y%m%d')
            for private in (self.shared_root, self.state, self.results):
                if target.is_relative_to(private) or private.is_relative_to(target):
                    raise ValueError('Trading ports mail destination must be separate from the archive and share')

    @classmethod
    def load(cls, path=None):
        p = Path(path or os.environ.get('LEARNDL_ARTIFACT_CONFIG', DEFAULT_CONFIG))
        values = json.loads(p.read_text()) if p.exists() else {}
        config = cls(**values)
        identity = config.state / 'source_host.json'
        if 'source_host' not in values and identity.exists():
            config.source_host = json.loads(identity.read_text())['source_host']
        return config

    @property
    def inbox(self):
        return PACKAGES.root(self.shared_root)

    @property
    def production(self):
        return self.production_root or self.results.parent


def sandboxed():
    return bool(os.environ.get('LEARNDL_AUTOFIX_ID')) or Path('/run/learndl-autofix.json').exists()


@contextlib.contextmanager
def _file_lock(path, *, production=False):
    if os.name == 'nt':
        import portalocker

        lock = portalocker.Lock(path, timeout=0)
        try:
            lock.acquire()
        except portalocker.exceptions.AlreadyLocked as exc:
            raise BlockingIOError(f'Artifact lock is busy: {path.name if production else path}') from exc
        try:
            yield
        finally:
            lock.release()
    else:
        import fcntl

        with path.open('a') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                if not production:
                    raise
                raise BlockingIOError(exc.errno, f'Artifact lock is busy: {path.name}') from exc
            yield


def locked(config, name, *, production=False):
    real_tree(config.state).mkdir(parents=True, exist_ok=True)
    return _file_lock(config.state / (name + '.lock'), production=production)


@dataclass(frozen=True)
class ArtifactSpec:
    source: Path
    kind: str = 'reports'
    category: str = 'custom'
    name: str = ''
    members: tuple[str, ...] = ()
    experiment: str = ''
    destination: str = ''
    run_id: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'source', Path(self.source).absolute())
        if self.kind not in ('reports', 'tensorboard', 'optuna') or not valid_category(self.category):
            raise ValueError('Unknown artifact route')
        if self.destination:
            safe_path(self.destination)


def valid_category(value):
    return isinstance(value, str) and bool(re.fullmatch('[a-z][a-z0-9_]{0,47}', value)) and value not in {
        'reports', 'tensorboard', 'optuna', 'model_experiments', 'source'}


def component(value):
    """Readable filesystem identity without collapsing distinct original names."""
    value = str(value)
    clean = re.sub(r'[^a-zA-Z0-9_.@-]+', '_', value).strip('._-')[:96] or 'unnamed'
    return clean if clean == value else clean + '_' + hashlib.sha256(value.encode()).hexdigest()[:10]


def exchange_category(category: str) -> str:
    return 'models' if category in ('model_training', 'model') else category


def archive_category(category: str) -> str:
    return {'model_training': 'models', 'model': 'models', 'rl': 'rl_experiment',
            'factor_sequence_fixes': 'factor_sequence'}.get(category, category)


def route(kind, category):
    if kind not in ('reports', 'tensorboard', 'optuna') or category not in CATEGORIES:
        raise ValueError('Unknown route')
    return Path('reports') / category if kind == 'reports' else Path(kind)


def checked_entries(archive, config):
    entries = archive.infolist()
    if len(entries) > config.max_files or sum(i.file_size for i in entries) > config.max_bytes:
        raise ValueError('Archive exceeds configured limits')
    names = set()
    files = set()
    for item in entries:
        name = item.filename.rstrip('/') if item.is_dir() else item.filename
        safe_path(name)
        key = unicodedata.normalize('NFC', name).casefold()
        mode = item.external_attr >> 16
        if key in names or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise ValueError('Duplicate, conflicting or special ZIP member')
        names.add(key)
        if not item.is_dir():
            files.add(key)
    if any(any(str(p) in files for p in PurePosixPath(n).parents if str(p) != '.') for n in names):
        raise ValueError('File/directory collision')
    return entries


def _copy(source, target):
    before = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f'Source changed during snapshot: {source}')


def _snapshot(spec, payload, config):
    source = real_tree(spec.source)
    if not source.exists():
        raise FileNotFoundError(source)
    if spec.kind == 'optuna':
        target = payload / (component(spec.name or source.stem) + '.zip')
        snap = payload.parent / 'snapshot.sqlite3'
        deadline = time.monotonic() + 60
        def progress(*args):
            if time.monotonic() > deadline:
                raise TimeoutError('SQLite backup exceeded 60 seconds')
        with contextlib.closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as db:
            with contextlib.closing(sqlite3.connect(snap)) as dst:
                db.backup(dst, pages=256, progress=progress)
        if snap.stat().st_size > config.max_bytes:
            raise ValueError('Database exceeds limit')
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
            _write_zip_member(z, snap, 'study.sqlite3')
        return
    sources = ([source / safe_path(n) for n in spec.members] if spec.members else
               sorted(source.rglob('*')) if source.is_dir() else [source])
    selected = []
    for p in sources:
        real_tree(p)
        if p.is_dir():
            continue
        if not stat.S_ISREG(p.stat().st_mode):
            raise ValueError('Special source file refused')
        selected.append(p)
    if not selected or len(selected) > config.max_files or sum(p.stat().st_size for p in selected) > config.max_bytes:
        raise ValueError('Empty source or source exceeds limits')
    signature = {p: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in selected}
    work = payload if spec.kind == 'reports' else payload.parent / 'events'
    for p in selected:
        rel = p.relative_to(source) if source.is_dir() else Path(p.name)
        safe_path(rel.as_posix())
        _copy(p, work / rel)
    if any((p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) != signature[p] for p in selected):
        raise ValueError('Source changed during batch snapshot')
    if source.is_dir() and not spec.members:
        if set(p for p in source.rglob('*') if not p.is_dir()) != set(selected):
            raise ValueError('Source inventory changed during snapshot')
    if spec.kind == 'tensorboard':
        if not any('tfevents' in p.name for p in selected):
            raise ValueError('No TensorBoard events')
        with zipfile.ZipFile(payload / (component(spec.name or source.name) + '.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(work.rglob('*')):
                if p.is_file():
                    _write_zip_member(z, p, 'tensorboard/' + p.relative_to(work).as_posix())


def _write_zip_member(archive, source, name):
    entry = zipfile.ZipInfo(name)
    entry.compress_type = zipfile.ZIP_DEFLATED
    with source.open('rb') as stream, archive.open(entry, 'w', force_zip64=True) as output:
        shutil.copyfileobj(stream, output, 1024 * 1024)


def publish_artifacts(task, run_id, artifacts, status='success', *, config=None, prepare_only=False,
                      build=None, adopt_legacy=False, production_versions=None,
                      receiver_inventory: dict[str, list[str]] | None = None) -> list[dict[str, Any]]:
    if sandboxed():
        return [{'status': 'skipped', 'reason': 'autofix'}]
    config = config or Config.load()
    if not config.enabled or config.role != 'publisher':
        return [{'status': 'skipped', 'reason': 'publisher disabled'}]
    outcomes = []
    groups = {}
    for spec in artifacts:
        groups.setdefault((spec.category, spec.experiment or str(task), spec.run_id or str(run_id)), []).append(spec)
    with locked(config, 'publish', production=production_versions is not None):
        atomic_json(config.state / 'source_host.json', {'source_host': config.source_host})
        for (category, experiment, group_run), specs in groups.items():
            try:
                outcomes.append(_prepare(task, group_run, list(dict.fromkeys(specs)), status, config, category,
                                         experiment, prepare_only, build, adopt_legacy, production_versions,
                                         receiver_inventory))
            except Exception as exc:
                failure = {'status': 'failed', 'sources': [str(s.source) for s in specs], 'error': str(exc)}
                atomic_json(config.state / 'failures' / (uuid.uuid4().hex + '.json'), failure)
                outcomes.append(failure)
    return outcomes


def _prepare(task, run_id, specs, status, config, category, experiment, prepare_only=False, build=None,
             adopt_legacy=False, production_versions=None, receiver_inventory=None) -> dict[str, Any]:
    # Mail callers use private temporary directories. The notification ID
    # identifies the logical message even when it is retried from a new directory.
    declaration = [] if category == 'mail_archive' else [asdict(s) | {'source': str(s.source)} for s in specs]
    identity = [2, config.source_host, task, run_id, category, experiment, declaration]
    if category == 'production' or production_versions is not None:
        if category != 'production' or not production_versions or build is not None:
            raise ValueError('Production requires explicit file versions')
        identity.append(production_versions)
    if build is not None:
        from src.shared.model_provenance import validate_build

        validate_build(build)
        if category != 'model_training':
            raise ValueError('Model build updates require model_training')
        identity = [2, config.source_host, task, run_id, category, experiment, build['fingerprint']]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ledger = config.state / 'outbox' / key / 'delivery.json'

    def deliver_prepared(record):
        if prepare_only:
            return record
        try:
            return _send(record, ledger, config)
        except Exception as exc:
            if production_versions is None:
                raise
            # The persisted outbox record remains prepared so the same package can retry.
            return record | {'status': 'failed', 'error': str(exc)}

    if ledger.exists():
        record = json.loads(ledger.read_text())
        record['outbox_key'] = key
        return deliver_prepared(record)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ledger.parent) as tmp:
        work = Path(tmp)
        payload = work / 'payload'
        payload.mkdir()
        artifacts = []
        source_files = {}
        # Isolate scratch databases/events for each spec; merge only checked payloads.
        for index, spec in enumerate(specs):
            part = work / str(index) / 'payload'
            part.mkdir(parents=True)
            _snapshot(spec, part, config)
            destination = spec.destination or ('results' if spec.kind == 'reports' else spec.kind)
            if category == 'model_training' and (build is not None or task == 'model_training') and spec.kind != 'reports' and not spec.destination:
                destination = f'results/{spec.kind}'
            safe_path(destination)
            paths = []
            for source in sorted(part.rglob('*')):
                if not source.is_file():
                    continue
                relative = Path(destination) / source.relative_to(part)
                target = payload / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError(f'Overlapping artifact destination: {relative}')
                if spec.kind == 'reports':
                    original = spec.source / source.relative_to(part) if spec.source.is_dir() else spec.source
                    source_files[relative.as_posix()] = {'source': str(original), 'sha256': digest(source)}
                source.rename(target)
                paths.append(relative.as_posix())
            artifacts.append({'kind': spec.kind, 'name': spec.name or spec.source.name,
                              'destination': destination, 'paths': paths})
        package_id = uuid.uuid4().hex
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        batch = stamp + '__' + package_id
        files = [{'path': p.relative_to(payload).as_posix(), 'size': p.stat().st_size, 'sha256': digest(p)}
                 for p in sorted(payload.rglob('*')) if p.is_file()]
        if build is not None:
            updates = real_tree(config.state / 'model_updates' / component(config.source_host))
            state_path = updates / (build['fingerprint'] + '.json')
            if not state_path.exists():
                previous = list(updates.glob('*/' + state_path.name))
                if len(previous) > 1:
                    raise ValueError('Multiple publication ledgers claim this model build')
                if previous:
                    atomic_json(state_path, json.loads(real_tree(previous[0]).read_text()))
            state = json.loads(state_path.read_text()) if state_path.exists() else {'sequence': 0, 'files': {}}
            # Persist sequence reservations before preparing the immutable outbox.
            # A crash can resend unchanged files but can never reuse a sequence.
            if receiver_inventory is None:
                files = [item for item in files
                         if adopt_legacy or state['files'].get(item['path']) != item['sha256']]
            else:
                files = [item for item in files if item['sha256'] not in receiver_inventory.get(item['path'], ())]
            if not files:
                return {'status': 'skipped', 'reason': 'model files unchanged'}
            members = {item['path'] for item in files}
            artifacts = [artifact | {'paths': [p for p in artifact['paths'] if p in members]}
                         for artifact in artifacts if any(p in members for p in artifact['paths'])]
            state['sequence'] += 1
            atomic_json(state_path, state)
        manifest = {'schema_version': 2, 'id': package_id, 'task': str(task),
                    'run_id': str(run_id), 'batch': batch, 'created_at': stamp, 'category': category,
                    'experiment': experiment, 'experiment_dir': component(experiment),
                    'status': status, 'host': config.source_host, 'host_dir': component(config.source_host),
                    'artifacts': artifacts, 'files': files}
        if production_versions is not None:
            from .production import PAYLOAD, finished_report, members

            if {item['path'] for item in files} != {f'{PAYLOAD}/{name}' for name in production_versions}:
                raise ValueError('Production file inventory changed')
            for item in files:
                path = item['path']
                stamp, size = production_versions[path.removeprefix(PAYLOAD + '/')]
                source = Path(source_files[path]['source']).stat()
                if (source.st_mtime_ns, source.st_size, item['size']) != (stamp, size, size):
                    raise ValueError(f'Production source changed during snapshot: {path}')
                if not finished_report(payload / path):
                    raise ValueError(f'Production report is still incomplete: {path}')
                item['mtime_ns'] = stamp
            members(manifest)
        if build is not None:
            from .model_builds import validate_model_members

            manifest.update(model_build=build, build_sequence=state['sequence'], adopt_legacy=adopt_legacy)
            validate_model_members(manifest)
        filename = batch + '.transfer.zip'
        archive = ledger.parent / 'package.zip'
        with zipfile.ZipFile(work / 'package.zip', 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr('manifest.json', json.dumps(manifest))
            for item in files:
                z.write(payload / item['path'], 'payload/' + item['path'])
        with zipfile.ZipFile(work / 'package.zip') as z:
            checked_entries(z, config)
        os.replace(work / 'package.zip', archive)
        with archive.open('rb') as f:
            os.fsync(f.fileno())
        record = {'id': package_id, 'status': 'prepared', 'filename': filename, 'outbox_key': key,
                  'route': (Path(exchange_category(category)) / component(experiment)).as_posix(), 'sha256': digest(archive),
                  'sources': [str(s.source) for s in specs], 'manifest': manifest,
                  'source_files': [source_files[item['path']] for item in files if item['path'] in source_files]}
        atomic_json(ledger, record)
        if build is not None:
            state['files'].update((item['path'], item['sha256']) for item in files)
            atomic_json(state_path, state)
    return deliver_prepared(record)


def send_prepared(records, config):
    """Publish only this task's frozen batches, updating references held by mail callbacks."""
    if sandboxed() or not config.enabled or config.role != 'publisher':
        for record in records:
            if record.get('status') == 'prepared':
                record.update(status='skipped', reason='publisher disabled or autofix')
        return records
    with locked(config, 'publish'):
        for record in records:
            if record.get('status') != 'prepared':
                continue
            try:
                key = record['outbox_key']
                if not re.fullmatch('[0-9a-f]{64}', key):
                    raise ValueError('Invalid outbox identity')
                ledger = config.state / 'outbox' / key / 'delivery.json'
                frozen = json.loads(ledger.read_text())
                if frozen['id'] != record['id']:
                    raise ValueError('Outbox identity changed')
                record.update(_send(frozen, ledger, config))
            except Exception as exc:
                record.update(status='failed', error=str(exc))
    return records


def _send(record, ledger, config) -> dict[str, Any]:
    if record['status'] == 'published':
        (ledger.parent / 'package.zip').unlink(missing_ok=True)
        return record
    PACKAGES.require_share(config.shared_root)
    archive = ledger.parent / 'package.zip'
    if digest(archive) != record['sha256']:
        raise ValueError('Spool checksum mismatch')
    target = real_tree(config.inbox / record['route'] / record['filename'])
    target.parent.mkdir(parents=True, exist_ok=True)
    # Outside the shared root, but on its filesystem for atomic publication.
    with tempfile.TemporaryDirectory(dir=config.shared_root.parent, prefix='.artifact-publish-') as tmp:
        staging = Path(tmp) / record['filename']
        _copy(archive, staging)
        if target.exists() and digest(target) != record['sha256']:
            raise ValueError('Publication conflict')
        PACKAGES.install(staging, target)
    record['status'] = 'published'
    atomic_json(ledger, record)
    archive.unlink(missing_ok=True)
    return record


def retry(config, *, category=None):
    if sandboxed() or not config.enabled or config.role != 'publisher':
        return []
    output = []
    with locked(config, 'publish', production=category == 'production'):
        pending = []
        for p in sorted((config.state / 'outbox').glob('*/delivery.json')):
            record = json.loads(p.read_text())
            if (record['status'] != 'published'
                    and (category is None or record.get('manifest', {}).get('category') == category)):
                pending.append((p, record))
        if category == 'production':
            pending.sort(key=lambda item: min(f['mtime_ns'] for f in item[1]['manifest']['files']))
        for p, record in pending:
            try:
                output.append(_send(record, p, config))
            except Exception as exc:
                failure = {'id': record['id'], 'status': 'failed', 'error': str(exc)}
                if category == 'production':
                    failure['manifest'] = record['manifest']
                output.append(failure)
    return output


def category_root(results, category):
    """Honor only the exact legacy report alias created by our migration tool."""
    root = real_tree(results) / category
    legacy = results / 'reports' / category / 'legacy' / category
    if root.is_symlink() and root.resolve() == legacy:
        return real_tree(legacy)
    return real_tree(root)


def _validate_identity(manifest):
    if not re.fullmatch('[0-9a-f]{32}', manifest['id']):
        raise ValueError('Invalid package ID')
    if manifest['schema_version'] == 2:
        if (not isinstance(manifest['host'], str) or not manifest['host'] or
                not isinstance(manifest['experiment'], str) or not manifest['experiment'] or
                not valid_category(manifest['category']) or
                component(manifest['experiment']) != manifest['experiment_dir'] or
                component(manifest['host']) != manifest['host_dir'] or
                not re.fullmatch(r'[0-9]{8}T[0-9]{12}Z', manifest['created_at']) or
                manifest['batch'] != manifest['created_at'] + '__' + manifest['id']):
            raise ValueError('Invalid experiment identity')
        return
    if manifest['schema_version'] != 1:
        raise ValueError('Unsupported schema')
    route(manifest['kind'], manifest['category'])
    if slug(manifest['task']) != manifest['task'] or manifest['batch'] != slug(manifest['run_id']) + '__' + manifest['id']:
        raise ValueError('Invalid task/batch')


def _target(manifest, config):
    """Historical target, also used by immutable pre-0.7.4 version patches."""
    _validate_identity(manifest)
    if manifest['schema_version'] == 2:
        return real_tree(category_root(config.results, manifest['category']) /
                         (manifest['host_dir'] + '__' + manifest['experiment_dir']) / manifest['batch'])
    base = config.results / ('reports' if manifest['kind'] == 'reports' else 'model_experiments')
    return real_tree(base / (manifest['category'] if manifest['kind'] == 'reports' else manifest['kind']) / manifest['task'] / manifest['batch'])


def archive_target(manifest, config):
    _validate_identity(manifest)
    if manifest['schema_version'] == 2:
        host, experiment = manifest['host_dir'], manifest['experiment_dir']
    else:
        host = component(manifest.get('host') or 'unknown')
        experiment = component(manifest.get('experiment') or manifest['task'])
    root = real_tree(config.results / 'external' / archive_category(manifest['category']) / host / experiment)
    if 'model_build' in manifest:
        from src.shared.model_provenance import validate_build

        if manifest['category'] != 'model_training' or type(manifest.get('build_sequence')) is not int or manifest['build_sequence'] < 1:
            raise ValueError('Invalid model build update')
        return real_tree(root / validate_build(manifest['model_build'])['name'])
    return real_tree(root / manifest['batch'])


def archived_batches(config, category=None):
    """Discover canonical batches only, excluding staged or relocated copies."""
    external = real_tree(config.results / 'external')
    pattern = (archive_category(category) if category else '*') + '/*/*/*/source.json'
    for source in sorted(external.glob(pattern), reverse=True):
        try:
            manifest = json.loads(real_tree(source).read_text())
            if category is not None and manifest['category'] != category:
                continue
            if archive_target(manifest, config) == source.parent:
                yield source.parent, manifest
        except (OSError, ValueError, TypeError, KeyError):
            continue


def received_batches(config, category=None):
    """Yield published archive folders with a durable local receipt."""
    for folder, manifest in archived_batches(config, category):
        if (config.state / 'received' / (manifest['id'] + '.json')).is_file():
            yield folder, manifest


def experiment_members(manifest):
    """Validate v2 role declarations against the complete payload inventory."""
    if manifest['schema_version'] == 1:
        return {i['path']: manifest['kind'] for i in manifest['files'] if manifest['kind'] != 'reports'}
    declared = set()
    experiments = {}
    for artifact in manifest['artifacts']:
        if artifact['kind'] not in ('reports', 'tensorboard', 'optuna'):
            raise ValueError('Unknown artifact kind')
        destination = safe_path(artifact['destination'])
        if not artifact['paths']:
            raise ValueError('Empty artifact')
        for name in artifact['paths']:
            path = safe_path(name)
            if name in declared or destination not in path.parents:
                raise ValueError('Overlapping or invalid artifact paths')
            declared.add(name)
            if artifact['kind'] != 'reports':
                if path.suffix != '.zip':
                    raise ValueError('Experiment payload must be a ZIP')
                experiments[name] = artifact['kind']
    if declared != {i['path'] for i in manifest['files']}:
        raise ValueError('Artifact inventory mismatch')
    return experiments


def received_member(manifest, name, experiments, *, folder=None):
    """Map historical model members without changing the recorded inventory."""
    original = safe_path(name)
    kind = experiments.get(name)
    if manifest.get('schema_version') == 2 and manifest.get('category') == 'model_training':
        canonical = None
        if original.parts[:2] == ('results', 'factor_residual'):
            canonical = Path('snapshot', *original.parts[1:])
        elif kind and original.parts[0] == kind:
            canonical = Path('results') / original
        if canonical is not None and (folder is None or real_tree(folder / canonical).exists()):
            return canonical
    return original


def _verify_target(target, manifest):
    if json.loads((target / 'source.json').read_text()) != manifest:
        raise ValueError('Existing target has different provenance')
    experiments = experiment_members(manifest)
    for item in manifest['files']:
        p = real_tree(target / received_member(manifest, item['path'], experiments, folder=target))
        if p.stat().st_size != item['size'] or digest(p) != item['sha256']:
            raise ValueError('Existing target content differs; package retained')


def _receive(archive, config):
    real_tree(archive)
    archive_hash = digest(archive)
    with zipfile.ZipFile(archive) as z:
        entries = checked_entries(z, config)
        if z.getinfo('manifest.json').file_size > 16 * 1024**2:
            raise ValueError('Oversized manifest')
        manifest = json.loads(z.read('manifest.json'))
        if manifest['schema_version'] not in (1, 2):
            raise ValueError('Unsupported schema')
        target = archive_target(manifest, config)
        production = manifest['category'] == 'production'
        if production:
            from .production import install, members

            members(manifest)
        if manifest['category'] == 'model_training' and (config.state / 'migrations/model-layout-0.7.23.pending.json').exists():
            raise ValueError('Model layout migration awaits verification; retry delivery afterwards')
        build_update = 'model_build' in manifest
        if build_update:
            from .model_builds import validate_model_members

            validate_model_members(manifest)
        experiments = experiment_members(manifest)
        expected_route = (Path(manifest['category']) / manifest['experiment_dir'] if manifest['schema_version'] == 2
                          else route(manifest['kind'], manifest['category']))
        routes = {expected_route}
        if manifest['schema_version'] == 2:
            routes.add(Path(exchange_category(manifest['category'])) / manifest['experiment_dir'])
            if manifest['category'] == 'model_training':
                routes.add(Path('model') / manifest['experiment_dir'])
        if archive.parent.relative_to(config.inbox) not in routes:
            raise ValueError('Route mismatch')
        listed = {}
        for item in manifest['files']:
            safe_path(item['path'])
            if item['path'].casefold() == 'source.json' or item['path'] in listed:
                raise ValueError('Reserved or duplicate manifest member')
            listed[item['path']] = item
        legacy_update = False
        if manifest['category'] == 'model_training' and not build_update:
            from .model_builds import LEGACY_LOG_MEMBERS

            legacy_update = (bool(LEGACY_LOG_MEMBERS.intersection(listed))
                             or (config.state / 'model_builds_ready.json').is_file())
        mapped = {name: received_member(manifest, name, experiments) for name in listed}
        paths = {str(p).casefold() for p in mapped.values()}
        if len(paths) != len(mapped) or any(str(parent).casefold() in paths
                                           for p in mapped.values() for parent in p.parents):
            raise ValueError('Overlapping received artifact paths')
        if not listed or set(i.filename for i in entries) != {'manifest.json', *('payload/' + n for n in listed)}:
            raise ValueError('Manifest/payload mismatch')
        receipt = config.state / 'received' / (manifest['id'] + '.json')
        previous = json.loads(receipt.read_text()) if receipt.exists() else None
        if previous and previous['sha256'] != archive_hash:
            raise ValueError('Package ID reused with different content')
        if build_update:
            from .model_builds import deletion_record

            deleted = deletion_record(config, manifest['host'], manifest['model_build']['fingerprint'])
            if deleted.is_file():
                return _finish_receive(archive, archive_hash, manifest, deleted)
        if previous and production:
            return _finish_receive(archive, archive_hash, manifest, previous['target'])
        if previous and (build_update or legacy_update):
            from .model_builds import locate_build

            stored = real_tree(previous['target'])
            current = locate_build(config, manifest, stored)
            if stored != current:
                atomic_json(receipt, previous | {'target': str(current)})
            return _finish_receive(archive, archive_hash, manifest, str(current))
        if previous and manifest.get('host') == config.source_host:
            legacy = config.results / 'custom/legacy' / _target(manifest, config).relative_to(config.results)
            if previous['target'] == str(legacy):
                target = real_tree(legacy)
        if previous and manifest['schema_version'] == 2 and manifest.get('category') in ('model_training', 'mail_archive'):
            return _finish_receive(archive, archive_hash, manifest, target)
        staging_parent = config.state if production else target.parent
        staging_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=staging_parent, prefix='.receive-') as tmp:
            staging = Path(tmp) / 'result'
            staging.mkdir()
            for name, item in listed.items():
                info = z.getinfo('payload/' + name)
                if info.file_size != item['size']:
                    raise ValueError('Manifest size mismatch')
                p = staging / mapped[name]
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, p.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
                if digest(p) != item['sha256']:
                    raise ValueError('Payload checksum mismatch')
                if name in experiments:
                    with zipfile.ZipFile(p) as inner:
                        checked_entries(inner, config)
                        if inner.testzip() is not None:
                            raise ValueError('Damaged experiment archive')
            if production:
                files = []
                result = install(config, manifest, staging, mapped, receipt_files=files)
                atomic_json(receipt, {'id': manifest['id'], 'sha256': archive_hash, 'files': files, **result})
                return _finish_receive(archive, archive_hash, manifest, result['target']) | result
            if build_update or legacy_update:
                from .model_builds import adopt_history, apply_update, legacy_target, locate_build

                if legacy_update:
                    target = locate_build(config, manifest, legacy_target(target.parent, manifest))
                else:
                    origin = target
                    target = locate_build(config, manifest, origin)
                if build_update and manifest.get('adopt_legacy'):
                    monitor = ROOT / '.local_resources/learndl_monitor'
                    with contextlib.ExitStack() as stack:
                        for folder in (monitor / 'model_preview', monitor / 'experiments'):
                            if folder.is_dir():
                                stack.enter_context(_file_lock(folder / 'operations.lock'))
                        target = adopt_history(target, manifest, config, monitor, origin)
                apply_update(target, staging, manifest, mapped, experiments, legacy=legacy_update, normalize=True)
                atomic_json(receipt, {'id': manifest['id'], 'sha256': archive_hash, 'target': str(target)})
                return _finish_receive(archive, archive_hash, manifest, target)
            atomic_json(staging / 'source.json', manifest)
            for directory in sorted((p for p in staging.rglob('*') if p.is_dir()), reverse=True):
                fsync_dir(directory)
            fsync_dir(staging)
            if target.exists():
                _verify_target(target, manifest)
            else:
                staging.rename(target)
                fsync_dir(target.parent)
        atomic_json(receipt, {'id': manifest['id'], 'sha256': archive_hash, 'target': str(target)})
    return _finish_receive(archive, archive_hash, manifest, target)


def _finish_receive(archive, archive_hash, manifest, target):
    if digest(archive) != archive_hash:
        raise ValueError('Package changed before cleanup')
    PACKAGES.remove(archive, after='on_receive')
    return {'status': 'received', 'id': manifest['id'], 'target': str(target)}


def _prune_empty_routes(config):
    """Remove only empty protocol route directories, never the inbox or share root."""
    errors = []

    def remove(directory):
        try:
            real_tree(directory)
            directory.rmdir()  # Atomic emptiness check; concurrent arrivals win.
        except (FileNotFoundError, ValueError):
            pass
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                errors.append({'status': 'cleanup_failed', 'directory': str(directory), 'error': str(exc)})

    for category in sorted(config.inbox.glob('*')):
        if category.is_symlink() or not category.is_dir():
            continue
        if category.name in ('tensorboard', 'optuna'):
            remove(category)  # Legacy v1 routes have no experiment level.
        elif category.name == 'reports' or valid_category(category.name):
            for experiment in sorted(category.glob('*')):
                if experiment.is_symlink() or not experiment.is_dir():
                    continue
                if (experiment.name in CATEGORIES if category.name == 'reports' else
                        not experiment.name.startswith('.') and component(experiment.name) == experiment.name):
                    remove(experiment)
            remove(category)
    return errors


def receive(config):
    if sandboxed() or not config.enabled or config.role != 'receiver':
        return []
    output = []
    with locked(config, 'receive'):
        PACKAGES.require_share(config.shared_root)
        real_tree(config.inbox)
        for p in sorted(config.inbox.rglob('*.transfer.zip')):
            try:
                output.append(_receive(p, config))
            except Exception as exc:
                output.append({'status': 'failed', 'file': str(p), 'error': str(exc)})
        if config.trading_ports_mail_dir is not None:
            from .trading_ports_mail import deliver

            try:
                output.extend(deliver(config, config.trading_ports_mail_dir))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                output.append({'status': 'failed', 'target': str(config.trading_ports_mail_dir), 'error': str(exc)})
        output.extend(_prune_empty_routes(config))
        from src.api.task_monitor.remote_archive import receive_task_logs
        output.extend(receive_task_logs(config))
        atomic_json(config.state / 'last_receive.json', output)
    return output
