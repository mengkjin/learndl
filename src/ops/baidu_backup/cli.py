"""Installed backup service and operator entry points."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import TextIO

from src.ops.scheduling.pause_state import contract_cutover, read_pauses

from .capture import DATA_ARCHIVE
from .remote import Baidu, RemoteError, atomic_json
from .restore import catalog, restore
from .worker import NODE_LIMIT, PackingStopped, Worker

__all__ = ['main']


def _emit(value: object, output: TextIO) -> None:
    json.dump(value, output, ensure_ascii=False, indent=2)
    output.write('\n')


def _run(config: dict, cloud: Baidu) -> int:
    state = Path(config['state'])
    with (state / 'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        status_path = state / 'status.json'
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        if previous.get('retry_at', 0) > time.time():
            return 0
        worker = Worker(config, cloud)
        with closing(worker.db):
            try:
                worker.tick()
            except PackingStopped as exc:
                error = {'error': str(exc), 'failures': 0, 'retry_at': time.time() + 60}
            except (RemoteError, OSError, ValueError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
                failures = previous.get('failures', 0) + 1
                message = str(exc) if isinstance(exc, RemoteError) else type(exc).__name__
                error = {'error': message, 'failures': failures,
                         'retry_at': time.time() + min(3600, 60 * 2**min(failures - 1, 6))}
            else:
                error = {}
            status = previous.get('remote', {}) | getattr(worker, 'remote_status', {})
            expires = status.get('credential_expires')
            if expires:
                status['credential_expires_soon'] = (datetime.fromisoformat(expires) -
                                                     datetime.now(timezone.utc)).total_seconds() < 86400
            atomic_json(status_path, worker.status() | {'remote': status, 'checked_at': time.time()} | error)
            base_point = (worker.get('runtime_base_point') if worker.get('rollback_generation')
                          == config.get('rollback_generation') else None)
    if not config.get('only') and (state / 'state-enabled').is_file():
        from .state_bundle import BasePoint
        from .state_tick import state_tick

        try:
            point = BasePoint(**base_point) if base_point else None
        except (TypeError, ValueError):
            point = None
        state_tick(config, cloud, point)
    return 0


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('command', choices=('tick', 'status', 'authorize', 'preflight', 'preview', 'list', 'restore', 'state-point', 'state-list', 'state-publish', 'state-recover'))
    parser.add_argument('--at', type=int)
    parser.add_argument('--path')
    parser.add_argument('--to', type=Path)
    parser.add_argument('--sample', action='store_true')
    parser.add_argument('--only', action='append', default=[])
    parser.add_argument('--month')
    parser.add_argument('--state-file', type=Path)
    parser.add_argument('--base-id')
    parser.add_argument('--base-sha256')
    parser.add_argument('--recovery-public', type=Path)
    parser.add_argument('--signing-public', type=Path)
    parser.add_argument('--recovery-private', type=Path)
    parser.add_argument('--state-sha256')
    parser.add_argument('--source-host')
    parser.add_argument('--restore-base', action='store_true')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    state = Path(config['state'])
    state.mkdir(parents=True, exist_ok=True)
    credential = state / 'credential.json'
    if args.sample:
        state = state / 'sample'
        state.mkdir(exist_ok=True)
        config = config | {'state': str(state)}
        if args.command == 'tick' and not args.only:
            parser.error('sample tick requires --only for each selected directory')
    elif (args.only or args.month) and args.command != 'preview':
        parser.error('--only and --month can be used for a preview or a sample')
    if args.month and not re.fullmatch(r'20[0-9]{2}-(0[1-9]|1[0-2])', args.month):
        parser.error('--month requires YYYY-MM')
    config['only'] = args.only
    config['month'] = args.month
    if args.command == 'preview':
        with TemporaryDirectory(prefix='backup-preview-', dir=state) as tmp:
            worker = Worker(config | {'state': tmp}, Baidu(Path(config['bridge']), state, ''))
            with closing(worker.db):
                worker.start('preview', '')
                while worker.get('phase') == 'scan':
                    worker.scan(time.monotonic() + 60)
                totals = worker.db.execute("SELECT count(*), coalesce(sum(json_extract(fp, '$[2]')), 0) FROM inventory").fetchone()
                oversized_nodes = worker.db.execute("""
                    SELECT bucket, sum(json_extract(fp, '$[2]')) AS bytes FROM inventory
                    WHERE bucket GLOB 'models/*/*/archive/*/*/*'
                    GROUP BY bucket HAVING bytes > ? ORDER BY bytes DESC
                    """, (NODE_LIMIT,)).fetchall()
                sample_months = worker.db.execute("""
                    SELECT bucket, count(*) AS files, sum(json_extract(fp, '$[2]')) AS bytes
                    FROM inventory WHERE bucket GLOB 'data/*/20[0-9][0-9]-[0-1][0-9]'
                    GROUP BY bucket HAVING files >= 3 ORDER BY bytes, bucket LIMIT 8
                    """).fetchall()
                _emit(worker.status() | {'files': totals[0], 'source_bytes': totals[1],
                      'oversized_model_nodes': [dict(row) for row in oversized_nodes],
                      'sample_months': [dict(row) for row in sample_months],
                      'excluded': ['data/Interim', DATA_ARCHIVE, 'models/*/*/snapshot', 'lock files and temporary files']}, sys.stdout)
        return 0
    if args.command == 'status':
        path = state / 'status.json'
        _emit(json.loads(path.read_text()) if path.exists() else {'phase': 'initial'}, sys.stdout)
        return 0
    if args.command == 'tick' and not args.sample:
        if not (state / 'enabled').is_file():
            return 0
        if pause_control := config.get('pause_control'):
            control = Path(pause_control)
            business = read_pauses(control).get('business')
            if 'business' in contract_cutover(control)[1] or (business and business['expires_at'] > time.time()):
                return 0
    target = (credential.parent / 'target').read_text().strip()
    if not target.startswith('/') or target == '/' or '..' in target.split('/') or target.endswith('/'):
        raise ValueError('Configure a dedicated absolute Baidu backup directory in target')
    cloud = Baidu(Path(config['bridge']), state, target + ('/sample' if args.sample else ''), credential)
    if args.command == 'state-point':
        from dataclasses import asdict

        from .state_publish import completed_point

        if args.at is None or args.at < 1:
            parser.error('state-point requires --at with the completed data and model sequence')
        _emit(asdict(completed_point(cloud, args.at)), sys.stdout)
        return 0
    if args.command == 'state-list':
        from .state_publish import state_receipts

        _emit({'state_receipts': state_receipts(cloud, args.at)}, sys.stdout)
        return 0
    if args.command == 'state-recover':
        from .state_crypto import recovery_keys
        from .state_recover import recover_state

        if not all((args.at, args.state_sha256, args.source_host, args.to,
                    args.recovery_private, args.signing_public)):
            parser.error('state-recover requires the exact point, checksum, host, recovery keys and empty destination')
        reserved = [state] + [Path(config[key]) for key in ('checkout', 'data', 'models', 'runtime') if config.get(key)]
        recipient, signer = recovery_keys(args.recovery_private, args.signing_public)
        _emit(recover_state(cloud, args.at, args.state_sha256, recipient, signer, args.to,
                            source_host=args.source_host, reserved=reserved, restore_base=args.restore_base), sys.stdout)
        return 0
    if args.command == 'state-publish':
        if (not args.sample and not (state / 'state-enabled').is_file()) or not all((
                args.at, args.base_id, args.base_sha256, args.state_file, args.recovery_public, args.signing_public)):
            parser.error('state-publish requires opt-in or --sample, a sealed file, exact base identity and both public keys')
        from .state_bundle import BasePoint
        from .state_crypto import MAX_SEALED_BYTES, verification_keys
        from .state_publish import publish_state

        from stat import S_ISREG

        if args.state_file.is_symlink() or not S_ISREG(args.state_file.stat().st_mode):
            parser.error('state-publish requires a regular sealed bundle file')
        with args.state_file.open('rb') as stream:
            sealed = stream.read(MAX_SEALED_BYTES + 1)
        recipient, signer = verification_keys(args.recovery_public, args.signing_public)
        point = BasePoint(args.at, args.base_id, args.base_sha256)
        receipt = publish_state(cloud, point, sealed, recipient, signer, staging=state)
        record = state / 'runtime-state-status.json'
        previous = json.loads(record.read_text()) if record.is_file() else {}
        if previous.get('base_sequence', 0) <= point.sequence and previous.get('sha256') != receipt['sha256']:
            atomic_json(record, {'base_sequence': point.sequence, 'sha256': receipt['sha256'],
                                 'published_at': time.time()})
        _emit(receipt, sys.stdout)
        return 0
    if args.command == 'authorize':
        cloud.authorize()
    elif args.command == 'tick':
        if not (control := config.get('pause_control')):
            return _run(config, cloud)
        directory = Path(control)
        # Same flock as rollback_admission, including the gap between check and commit.
        with (directory / 'data-rollback.lock').open('a') as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            try:
                (directory / 'data-rollback.json').lstat()
            except FileNotFoundError:
                pass
            else:
                return 0
            try:
                generation = json.loads((directory / 'backup-generation.json').read_text())['rollback']
            except FileNotFoundError:
                generation = None
            return _run(config | {'rollback_generation': generation}, cloud)
    elif args.command == 'preflight':
        _emit({'credential': cloud.rpc('credential'), 'quota': cloud.rpc('quota'),
               'target': target, 'entries': sum(1 for _ in cloud.items(target))}, sys.stdout)
    else:
        snapshot = catalog(cloud, args.at, (args.path or '').strip('/'))
        if args.command == 'list':
            _emit(snapshot, sys.stdout)
        elif args.to is None:
            parser.error('restore requires --to')
        else:
            _emit({'restored': restore(cloud, snapshot['files'], args.to),
                   'sequence': snapshot['sequence'], 'gaps': snapshot['gaps']}, sys.stdout)
    return 0
