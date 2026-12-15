"""Publish independently sealed runtime state against an existing data/model point."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

from .remote import Baidu, RemoteError, atomic_json
from .restore import MARKER, _document
from .state_bundle import BasePoint
from .state_crypto import MAX_SEALED_BYTES, verify_seal

__all__ = ['completed_point', 'verify_base', 'publish_state', 'state_receipts']

_STATE_PREFIX = 'runtime-state-v1'


def completed_point(cloud: Baidu, sequence: int) -> BasePoint:
    """Resolve a known sequence to its original manifest digest."""
    entries = []
    for item in cloud.items(cloud.root + '/commits'):
        match = MARKER.fullmatch(item['path'].rsplit('/', 1)[-1])
        if match and int(match[1]) == sequence and not item['isdir']:
            entries.append((item, match[2]))
    if len(entries) != 1:
        raise RemoteError('The selected sequence is absent or ambiguous')
    item, identity = entries[0]
    marker = _document(cloud, item)
    point = BasePoint(sequence, identity, marker['manifest']['sha256'])
    verify_base(cloud, point)
    return point


def verify_base(cloud: Baidu, point: BasePoint) -> None:
    """Establish that the exact named data/model checkpoint finished its scan."""
    name = f'{point.sequence:016d}-{point.batch_id}.json'
    marker = cloud.find(f'{cloud.root}/commits/{name}')
    if marker is None or marker.get('isdir'):
        raise RemoteError('The paired data and model commit is absent')
    saved = _document(cloud, marker)
    batch, ref = saved['batch'], saved['manifest']
    if (batch['seq'], batch['id'], ref['sha256']) != (
            point.sequence, point.batch_id, point.manifest_sha256):
        raise RemoteError('The paired data and model commit identity differs')
    manifest = _document(cloud, {'fs_id': ref['fs_id'], 'size': ref['bytes'], 'encoding': ref.get('encoding')},
                         point.manifest_sha256, prefix='__runtime_backup_binding__')
    if manifest['batch'] != batch or manifest.get('complete_scan') is not True:
        raise RemoteError('The paired data and model scan has not been completed')


def publish_state(cloud: Baidu, point: BasePoint, blob: bytes, recipient: X25519PublicKey,
                  signer: Ed25519PublicKey, *, staging: Path) -> dict:
    """Keep state objects separate and publish a commit only after verified readback."""
    verify_seal(blob, recipient, signer, binding=point.binding())
    verify_base(cloud, point)
    identity = sha256(blob).hexdigest()
    prefix = f'{cloud.root}/{_STATE_PREFIX}'
    object_path = f'{prefix}/objects/{identity}.state'
    commit_path = f'{prefix}/commits/{point.sequence:016d}-{identity}.json'
    quota = cloud.rpc('quota')
    if (cloud.find(object_path) is None and quota['total'] - quota['used'] < len(blob)):
        raise RemoteError('Insufficient cloud capacity for the sealed state bundle')
    for directory in (prefix, prefix + '/objects', prefix + '/commits'):
        cloud.mkdir(directory)
    with TemporaryDirectory(prefix='state-publish-', dir=staging) as temporary:
        root = Path(temporary)
        sealed = root / 'sealed'
        sealed.write_bytes(blob)
        uploaded = cloud.upload(sealed, object_path)
        cloud.verify(sealed, object_path, uploaded, readback=True)
        commit_body = {'format': 1, 'base': asdict(point), 'sha256': identity, 'bytes': len(blob),
                       'fs_id': uploaded['fs_id'], 'object': object_path}
        commit = root / 'commit.json'
        atomic_json(commit, commit_body)
        marker = cloud.upload(commit, commit_path)
        cloud.verify(commit, commit_path, marker, readback=True)
    return commit_body


def state_receipts(cloud: Baidu, at: int | None = None) -> list[dict]:
    """List completed state uploads separately from ordinary data/model history."""
    prefix = f'{cloud.root}/{_STATE_PREFIX}'
    if cloud.find(prefix) is None:
        return []
    commits: list[dict] = []
    for entry in cloud.items(prefix + '/commits'):
        if entry.get('isdir') or not 0 < entry['size'] <= 8192:
            continue
        with cloud.read(entry['fs_id'], entry['size']) as stream:
            raw = stream.read(8193)
        if len(raw) != entry['size']:
            raise RemoteError('Invalid cloud state commit length')
        record = json.loads(raw)
        base = BasePoint(**record['base'])
        identity = record['sha256']
        if (record['format'] != 1 or len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity)
                or entry['path'] != f'{prefix}/commits/{base.sequence:016d}-{identity}.json'
                or record['object'] != f'{prefix}/objects/{identity}.state'
                or not 0 < record['bytes'] <= MAX_SEALED_BYTES):
            raise RemoteError('Invalid cloud state commit')
        if at is None or base.sequence == at:
            commits.append(record)
    return sorted(commits, key=lambda record: (record['base']['sequence'], record['sha256']))
