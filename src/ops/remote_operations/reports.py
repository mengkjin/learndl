"""Durable, bounded remote reports owned by a separate single-instance helper."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import time
from typing import Literal

import portalocker

from src.ops.artifact_exchange.core import ArtifactSpec, archive_target
from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.ops.artifact_exchange.research import publish_safe
from src.ops.console import logger
from src.shared.file_ops import atomic_bytes, real_tree

from .protocol import Pairing, Request, canonical, identifier, request_digest
from .paths import receipt_database

__all__ = ['handle', 'worker', 'received_report', 'training_deliveries', 'main']

_Result = tuple[Literal['succeeded', 'unavailable', 'rejected'], dict[str, object]]
_REPORT = 'summary.json'
_LIMIT = 2 * 1024 * 1024
_SCHEMA = '''CREATE TABLE IF NOT EXISTS remote_report (
    id TEXT PRIMARY KEY, actor TEXT NOT NULL, generation TEXT NOT NULL, host TEXT NOT NULL,
    role TEXT NOT NULL, kind TEXT NOT NULL, digest TEXT NOT NULL, parameters TEXT NOT NULL,
    created REAL NOT NULL, updated REAL NOT NULL, phase TEXT NOT NULL, bundle TEXT, result TEXT
)'''


def _enabled() -> bool:
    from src.ops.scheduling.config import installed_config

    installed = installed_config() or {}
    return bool(installed.get('watchdog', {}).get('jobs', {}).get('remote_reports', {}).get('enabled'))


def handle(peer: Pairing, request: Request, now: float, database: sqlite3.Connection) -> _Result:
    """Register work in the same transaction as the signed intake receipt."""
    database.execute(_SCHEMA)
    if request['operation'] == 'report.status':
        row = database.execute('''SELECT id,kind,phase,bundle,result FROM remote_report
            WHERE id=? AND actor=? AND generation=?''',
                               (request['parameters']['request_id'], peer.actor, peer.generation)).fetchone()
        if row is None:
            return 'unavailable', {'code': 'report_request_not_found'}
        identity, kind, phase, artifact, result = row
        return 'succeeded', {'code': 'report_status', 'request_id': identity, 'operation': kind,
                             'phase': phase, 'artifact_id': artifact,
                             'result': json.loads(result) if result else None}
    if request['operation'] not in ('analysis.ic', 'diagnostic.collect'):
        return 'rejected', {'code': 'unknown_report_operation'}
    if not _enabled():
        return 'unavailable', {'code': 'report_worker_unavailable'}
    total = database.execute('''SELECT count(*) FROM remote_report
                             WHERE actor=? AND phase IN ('queued','running','prepared')''', (peer.actor,)).fetchone()[0]
    if total >= 16:
        return 'unavailable', {'code': 'report_queue_full'}
    values = (request['id'], peer.actor, peer.generation, peer.server, peer.role, request['operation'],
              request_digest(request), canonical(request['parameters']).decode('ascii'), now, now)
    inserted = database.execute('''INSERT OR IGNORE INTO remote_report
            VALUES (?,?,?,?,?,?,?,?,?,?,'queued',NULL,NULL)''', values).rowcount
    if inserted != 1:
        return 'rejected', {'code': 'report_identity_already_in_use'}
    return 'succeeded', {'code': 'report_registered', 'request_id': request['id']}


def _file(identity: str) -> Path:
    from src.proj import PATH

    return real_tree(PATH.rslt_custom / 'remote_reports' / identifier(identity) / _REPORT)


def _records(config: Config) -> sqlite3.Connection:
    db = sqlite3.connect(receipt_database(config), timeout=2)
    db.row_factory = sqlite3.Row
    try:
        db.execute(_SCHEMA)
    except sqlite3.Error:
        db.close()
        raise
    return db


def _cached(row: sqlite3.Row, path: Path) -> dict | None:
    try:
        with path.open('rb') as stream:
            raw = stream.read(_LIMIT + 1)
    except FileNotFoundError:
        return None
    if len(raw) > _LIMIT:
        raise ValueError('Existing report exceeds its budget')
    package = json.loads(raw)
    if (not isinstance(package, dict) or package.get('id') != row['id'] or package.get('host') != row['host']
            or package.get('digest') != row['digest'] or not isinstance(package.get('content'), dict)):
        raise ValueError('Frozen report does not match its request')
    if not isinstance(package['content'].get('code'), str):
        raise ValueError('Frozen report has no result code')
    return package['content']


def _actor(config: Config, row: sqlite3.Row) -> bool:
    try:
        peer = Pairing.load(config, actor=row['actor'])
    except (OSError, ValueError):
        return False
    return peer.generation == row['generation'] and peer.server == row['host'] and peer.role == row['role']


def _compute(config: Config, identity: str) -> int:
    from .report_content import ReportUnavailable, diagnostic, ic_summary

    with closing(_records(config)) as db:
        row = db.execute("SELECT * FROM remote_report WHERE id=? AND phase='running'", (identifier(identity),)).fetchone()
    if row is None or not _actor(config, row):
        return 2
    path = _file(identity)
    if _cached(row, path) is not None:
        return 0
    parameters = json.loads(row['parameters'])
    try:
        if row['kind'] == 'analysis.ic':
            content = ic_summary(parameters)
        else:
            content = diagnostic(config, parameters['run_id'])
    except ReportUnavailable as exc:
        content = {'code': str(exc), 'unavailable': True}
    # Freeze before touching Syncthing. The retry path only ever republishes this file.
    packet = canonical({'id': identity, 'host': row['host'], 'digest': row['digest'], 'content': content})
    if len(packet) > _LIMIT:
        raise ValueError('Report exceeds its output budget')
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_bytes(path, packet)
    return 0


def _record(db: sqlite3.Connection, row: sqlite3.Row, phase: str, *, code: str | None = None,
            artifact: str | None = None) -> None:
    result = json.dumps({'code': code}) if code else None
    with db:
        db.execute('UPDATE remote_report SET updated=?,phase=?,bundle=?,result=? WHERE id=?',
                   (time(), phase, artifact, result, row['id']))


def _allowed_to_compute(row: sqlite3.Row) -> bool:
    if row['kind'] == 'diagnostic.collect':
        return True
    from src.ops.scheduling.autofix_store import state_dir
    from src.ops.scheduling.rollback_control import active as rollback_active
    from src.ops.scheduling.task_pause import paused
    from src.ops.scheduling.training_maintenance import maintenance_request
    from src.proj.util.script.fit_lock import FitLock

    return not (paused() or rollback_active(state_dir()) or FitLock.production_requested()
                or maintenance_request('research'))


def _work_one(config: Config, db: sqlite3.Connection, row: sqlite3.Row) -> None:
    if not _actor(config, row):
        _record(db, row, 'rejected', code='pairing_retired')
        return
    try:
        path = _file(row['id'])
        content = _cached(row, path)
    except (OSError, ValueError, RecursionError):
        _record(db, row, 'needs_review', code='invalid_frozen_report')
        return
    if content is None:
        if row['phase'] != 'queued':
            _record(db, row, 'needs_review', code='completed_report_missing')
            return
        if not _allowed_to_compute(row):
            return
        _record(db, row, 'running')
        try:
            result = subprocess.run([sys.executable, '-m', 'src.ops.remote_operations.reports', 'compute', row['id']],
                                    timeout=45, capture_output=True, check=False)
            code = None if result.returncode == 0 else 'report_worker_failed'
        except subprocess.TimeoutExpired:
            code = 'report_budget_exceeded'
        try:
            content = _cached(row, path)
        except (OSError, ValueError, RecursionError):
            _record(db, row, 'needs_review', code='invalid_frozen_report')
            return
        if content is None:
            _record(db, row, 'needs_review', code=code or 'completed_report_missing')
            return
    if not _actor(config, row):
        _record(db, row, 'rejected', code='pairing_retired')
        return
    if content.get('unavailable'):
        _record(db, row, 'rejected', code=content['code'])
        return
    _record(db, row, 'prepared')
    category = 'model_compare' if row['kind'] == 'analysis.ic' else 'remote_diagnostics'
    batch = publish_safe('remote_reports', row['id'], [ArtifactSpec(
        path.parent, category=category, experiment=row['actor'], destination='results', members=(_REPORT,))])
    if batch and batch[0].get('status') == 'published':
        _record(db, row, 'published', code=str(content['code']), artifact=batch[0]['id'])


def worker(config: Config | None = None) -> int:
    """Process a single queued operation outside Watchdog and task monitoring."""
    config = config or Config.load()
    if not config.enabled or config.role != 'publisher' or sandboxed() or not _enabled():
        return 0
    database = receipt_database(config)
    if not database.is_file():
        return 0
    try:
        with portalocker.Lock(str(database.with_name('reports-worker.lock')), timeout=0), closing(_records(config)) as db:
            row = db.execute("""SELECT * FROM remote_report
                WHERE phase IN ('queued','running','prepared') AND (phase!='prepared' OR updated<=?)
                ORDER BY CASE WHEN phase='prepared' THEN updated ELSE created END, id LIMIT 1""", (time() - 55,)).fetchone()
            if row is not None and row['phase'] == 'queued' and row['kind'] == 'analysis.ic' and not _allowed_to_compute(row):
                row = db.execute("""SELECT * FROM remote_report
                    WHERE phase='running' OR (phase='prepared' AND updated<=?)
                       OR (phase='queued' AND kind='diagnostic.collect')
                    ORDER BY CASE WHEN phase='prepared' THEN updated ELSE created END, id LIMIT 1""", (time() - 55,)).fetchone()
            if row is not None:
                _work_one(config, db, row)
    except portalocker.LockException:
        return 0
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        logger.warning('Remote report worker could not advance: %s', type(exc).__name__)
        return 1
    return 0


def received_report(config: Config, host: str, receipt: dict) -> dict | None:
    """Read a committed receiver batch only after a matching signed publication result."""
    try:
        identity = identifier(receipt.get('artifact_id'))
        request = identifier(receipt.get('request_id'))
        path = real_tree(config.state / 'received' / (identity + '.json'))
        with path.open('rb') as stream:
            value = json.loads(stream.read(8192))
        if not isinstance(value, dict) or value.get('id') != identity or not isinstance(value.get('target'), str):
            return None
        target = real_tree(Path(value['target']))
        if not target.is_relative_to(config.results / 'external'):
            return None
        with real_tree(target / 'source.json').open('rb') as stream:
            manifest = json.loads(stream.read(65536))
        if (manifest['id'] != identity or manifest['host'] != host or manifest['run_id'] != request
                or manifest['task'] != 'remote_reports' or archive_target(manifest, config) != target):
            return None
        member = 'results/' + _REPORT
        file, = (file for file in manifest['files'] if file['path'] == member)
        with real_tree(target / member).open('rb') as stream:
            raw = stream.read(_LIMIT + 1)
        if len(raw) > _LIMIT or sha256(raw).hexdigest() != file['sha256']:
            return None
        packet = json.loads(raw)
        if packet['id'] == request and packet['host'] == host and isinstance(packet['content'], dict):
            return packet['content']
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def training_deliveries(config: Config, host: str, result: dict) -> list[dict[str, object]]:
    """Report local build acknowledgement against its actual archive index."""
    from src.ops.artifact_exchange.model_builds import load

    published = result.get('published_artifacts')
    if not isinstance(published, list):
        return []
    items = []
    for item in published[:16]:
        if not isinstance(item, dict):
            continue
        try:
            identity = identifier(item.get('artifact_id'))
            root = real_tree(config.results / 'external' / 'models')
            receipt = load(config.state / 'received' / (identity + '.json'), {})
            if not isinstance(receipt, dict) or receipt.get('id') != identity:
                raise ValueError('Receiver has not acknowledged this model artifact')
            target = real_tree(Path(receipt['target']))
            if not target.is_relative_to(root):
                raise ValueError('Receiver build is outside its archive')
            index = load(target / 'build.json', {})
            accepted = index.get('host') == host and index.get('build', {}).get('name') == item.get('build')
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            accepted = False
        items.append({'artifact_id': item.get('artifact_id'), 'build': item.get('build'), 'mac_received': accepted})
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker', 'compute'))
    parser.add_argument('request_id', nargs='?')
    options = parser.parse_args(argv)
    if options.action == 'worker':
        return worker()
    if not options.request_id:
        parser.error('compute requires an already claimed request')
    try:
        config = Config.load()
        if not config.enabled or config.role != 'publisher' or sandboxed() or not _enabled():
            return 2
        return _compute(config, options.request_id)
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        logger.warning('Remote report computation unavailable: %s', type(exc).__name__)
        return 1


if __name__ == '__main__':
    sys.exit(main())
