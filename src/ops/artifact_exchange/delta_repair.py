"""Resolve a delta repair notice against the sender's immutable delivery ledger."""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import time

from src.shared.artifact_config import Config
from src.shared.file_ops import atomic_json, file_sha256 as digest, real_tree
from .share import component, copy_frozen, PACKAGES, RUNTIME_STATE

__all__ = ['notice', 'repair_requests', 'cache_root']

_HEX = re.compile(r'[0-9a-f]{64}')


def cache_root(config: Config) -> Path:
    return real_tree(config.state / 'member_delta' / component(config.source_host))


def _published_packet(config: Config, outbox_key: object, package_id: str, category: str) -> dict | None:
    """Shared requests may identify a published packet, never a source path."""
    if not isinstance(outbox_key, str) or not re.fullmatch('[0-9a-f]{64}', outbox_key):
        return None
    if not re.fullmatch('[0-9a-f]{32}', package_id):
        return None
    path = real_tree(config.state / 'outbox' / outbox_key / 'delivery.json')
    if not path.is_file():
        return None
    record = json.loads(path.read_bytes())
    manifest = record.get('manifest', {})
    if (record.get('status') == 'published' and manifest.get('id') == package_id
            and manifest.get('category') == category and manifest.get('host') == config.source_host):
        return record
    return None


def _channel(config: Config, host: str) -> Path:
    return real_tree(RUNTIME_STATE.root(config.shared_root) / 'member_delta' / component(host))


def notice(config: Config, manifest: dict, archive_hash: str, status: str) -> Path:
    key = manifest['delta_key']
    if not _HEX.fullmatch(key):
        raise ValueError('Invalid member delta outbox key')
    folder = _channel(config, manifest['host']) / manifest['id']
    notice = {'key': key, 'archive': archive_hash, 'category': manifest['category']}
    path = folder / status
    if RUNTIME_STATE.document(path) != notice:
        RUNTIME_STATE.publish_json(path, notice)
    return folder


def _service(config: Config, folder: Path) -> None:
    ack = real_tree(folder / 'received.json')
    requests = [real_tree(p) for p in folder.glob('*.request.json') if _HEX.fullmatch(p.name.split('.')[0])]
    notices = ([ack] if ack.is_file() else []) + requests
    if not notices:
        return
    if any(p.stat().st_size > 512 for p in notices):
        raise ValueError('Oversized member delta notice')
    message = RUNTIME_STATE.document(notices[0])
    if not message:
        return
    key = message.get('key')
    category = message.get('category')
    if category not in ('model_training', 'production'):
        raise ValueError('Invalid member delta recovery category')
    record = _published_packet(config, key, folder.name, category)
    if (not isinstance(key, str) or not record or record['sha256'] != message.get('archive')
            or record['manifest'].get('delta_key') != key):
        raise ValueError('Member delta request does not match the published package')
    manifest = record['manifest']
    backup = real_tree(config.state / 'outbox' / key / folder.name)
    delivered = real_tree(backup.parent / 'delta_received.json')
    checksums = {item['sha256'] for item in manifest['files'] if 'delta' in item}
    if ack == notices[0] or RUNTIME_STATE.document(delivered) == message:
        # A late request can arrive after receipt cleanup. Persist the ACK first.
        atomic_json(delivered, message)
        for checksum in checksums:
            real_tree(backup / checksum).unlink(missing_ok=True)
            real_tree(folder / checksum).unlink(missing_ok=True)
            real_tree(folder / (checksum + '.request.json')).unlink(missing_ok=True)
        ack.unlink(missing_ok=True)
        for empty in (backup, folder):
            if empty.is_dir() and not any(empty.iterdir()):
                empty.rmdir()
        return
    for request in requests:
        checksum = request.name.removesuffix('.request.json')
        if checksum not in checksums or RUNTIME_STATE.document(request) != message:
            raise ValueError('Unrecognized member delta repair request')
        full = real_tree(folder / checksum)
        if full.is_file() and digest(full) == checksum:
            continue
        with tempfile.TemporaryDirectory(dir=config.shared_root.parent) as tmp:
            stage = Path(tmp) / 'full'
            copy_frozen(real_tree(backup / checksum), stage)
            if digest(stage) != checksum:
                raise ValueError('Frozen repair member changed')
            PACKAGES.install(stage, full)


def repair_requests(config: Config) -> list[dict]:
    """Under the publisher lock, serve requests independently of ordinary retries."""
    if not (config.shared_root / '.stfolder').exists():
        return []
    root = _channel(config, config.source_host)
    errors = []
    for folder in sorted(root.glob('*')):
        if not re.fullmatch('[0-9a-f]{32}', folder.name):
            continue
        try:
            _service(config, real_tree(folder))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({'status': 'failed', 'id': folder.name, 'error': str(exc),
                           'attempt_receipt': 'member delta recovery'})
    # Eviction never touches a pending snapshot. A cold build resumes with full bytes.
    expiry = time.time() - 30 * 86400
    for path in cache_root(config).glob('*/*'):
        if _HEX.fullmatch(path.name) and real_tree(path).is_file() and path.stat().st_mtime < expiry:
            path.unlink(missing_ok=True)
    return errors
