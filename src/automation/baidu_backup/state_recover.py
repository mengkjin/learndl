"""Recover and inspect a sealed runtime bundle in a new offline directory."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import time
from zipfile import ZipFile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from .remote import Baidu, RemoteError, atomic_json, sync_dir
from .restore import catalog, restore
from .state_bundle import BasePoint, inspect_state
from .state_crypto import MAX_SEALED_BYTES, open_state
from .state_publish import state_receipts, verify_base

__all__ = ['recover_state']

_DIGEST = re.compile(r'[0-9a-f]{64}')


def _destination(target: Path, reserved: Sequence[Path]) -> Path:
    target = target.absolute()
    if any(part.is_symlink() for part in (target, *target.parents)):
        raise ValueError('Recovery destination contains a symbolic link')
    target = target.resolve()
    for protected in reserved:
        root = protected.resolve()
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError('Recovery destination overlaps a deployed project or backup folder')
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError('Recovery destination must be new or empty')
    return target


def _read_state(cloud: Baidu, meta: dict) -> bytes:
    size = meta.get('bytes')
    if type(size) is not int or not 0 < size <= MAX_SEALED_BYTES:
        raise RemoteError('Unexpected state bundle size')
    with cloud.read(meta['fs_id'], size) as stream:
        content = stream.read(size + 1)
    if len(content) != size or sha256(content).hexdigest() != meta['sha256']:
        raise RemoteError('Cloud state object checksum mismatch')
    return content


def _operation_counts(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    expected = {'succeeded', 'unavailable', 'rejected'}
    results: dict[str, int] = {}
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise sqlite3.DatabaseError('Recovered remote-operation table is corrupt')
        for row, in db.execute('SELECT receipt FROM remote_receipt'):
            state = json.loads(row).get('state')
            phase = state if isinstance(state, str) and state in expected else 'needs_review'
            results[phase] = results.get(phase, 0) + 1
    return results


def recover_state(
    cloud: Baidu, sequence: int, identity: str, recipient: X25519PrivateKey, signer: Ed25519PublicKey,
    target: Path, *, source_host: str, reserved: Sequence[Path], restore_base: bool = False,
) -> dict:
    """Match the cloud point, validate member content and hand off an isolated copy."""
    if not _DIGEST.fullmatch(identity) or sequence < 1 or not source_host:
        raise ValueError('Exact sequence, package checksum and source host are required')
    target = _destination(target, reserved)
    started = time()
    matches = [item for item in state_receipts(cloud, at=sequence) if item['sha256'] == identity]
    if len(matches) != 1:
        raise RemoteError('The runtime state commit is absent or ambiguous')
    found = matches[0]
    base = BasePoint(**found['base'])
    verify_base(cloud, base)
    payload = open_state(_read_state(cloud, found), recipient, signer, binding=base.binding())
    manifest = inspect_state(payload)
    if manifest['base'] != asdict(base) or manifest.get('host') != source_host:
        raise ValueError('Runtime state package does not belong to the selected host and backup point')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.state-recovery-', dir=target.parent) as temporary:
        staging = Path(temporary).resolve()
        ready = staging / 'candidate'
        ready.mkdir(mode=0o700)
        evidence = ready / 'evidence'
        evidence.mkdir()
        keys = sorted(manifest['files'])
        with ZipFile(BytesIO(payload)) as archive:
            for key in keys:
                destination = evidence / key
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(archive.read(key))
                    stream.flush()
                    os.fsync(stream.fileno())
        verified_base_files = None
        base_gaps = None
        if restore_base:
            selection = catalog(cloud, at=sequence)
            verified_base_files = restore(cloud, selection['files'], ready / 'data-models')
            base_gaps = selection['gaps']
        reports = {'format': 1, 'source_host': source_host, 'git_revision': manifest['git_revision'],
                   'base': asdict(base), 'state_sha256': identity, 'captured_at_ns': manifest['finished_ns'],
                   'started_at': started, 'finished_at': time(), 'disposition': 'review_required',
                   'state_members': len(keys), 'missing_state': manifest.get('coverage', {}),
                   'base_files_recovered': verified_base_files, 'base_gaps': base_gaps,
                   'remote_operations': _operation_counts(evidence / 'remote' / 'receipts.sqlite'),
                   'rollback_evidence_present': 'rollback/data-rollback.json' in keys,
                   'possible_training_resumes': sum(key.startswith('training/resumes/') for key in keys)}
        atomic_json(ready / 'state-manifest.json', manifest)
        atomic_json(ready / 'recovery-report.json', reports)
        atomic_json(ready / 'recovery-hold.json', {'state': 'review_required', 'base': asdict(base),
                                                  'source_host': source_host, 'state_sha256': identity})
        # Never promote evidence into a runtime directory or overwrite existing evidence.
        _destination(target, reserved)
        os.rename(ready, target)
        sync_dir(target.parent)
    return reports
