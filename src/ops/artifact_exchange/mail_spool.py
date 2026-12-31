"""Publish retained logical notifications from the private outbox to the shared mail archive."""
from __future__ import annotations

from contextlib import suppress
from email import message_from_bytes, policy
from pathlib import Path
import re
import time

from src.proj.util.web.mail_notifications import notification_directory, read_record
from src.shared.file_ops import atomic_json, real_tree
from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.shared.file_ops import file_sha256 as digest
from .core import locked
from .mail_archive import publish_archive

__all__ = ['deliver_pending']


def _publish(root, folder, metadata, config):
    if folder != notification_directory(root, metadata['notification_id']):
        raise ValueError('Invalid mail notification identity')
    eml = real_tree(folder / 'message.eml')
    originals = []
    if not eml.is_file() or digest(eml) != metadata['message_sha256']:
        raise ValueError('Mail notification checksum mismatch')
    for item in metadata.pop('originals'):
        path = item.get('file')
        if path is None:
            originals.append((item['name'], 'missing'))
            continue
        if not re.fullmatch(r'[0-9]+', path):
            raise ValueError('Invalid mail attachment path')
        source = real_tree(folder / path)
        if not source.is_file() or digest(source) != item['sha256']:
            raise ValueError('Mail attachment checksum mismatch')
        originals.append((item['name'], source))
    metadata.pop('message_sha256')
    metadata.pop('fingerprint')
    metadata.pop('sync')
    smtp = folder / 'smtp.json'
    if smtp.is_file():
        metadata['smtp_status'] = read_record(smtp)['status']
    raw = eml.read_bytes()
    record, = publish_archive(config, message_from_bytes(raw, policy=policy.default), metadata, originals=originals, raw_message=raw)
    if record['status'] != 'published':
        raise RuntimeError(record.get('error') or record.get('reason') or record['status'])
    atomic_json(folder / 'published.json', {'package_id': record['id']})


def deliver_pending(root, *, config=None, max_messages=20, notification_id=None):
    """Return delivery progress without sharing the SMTP lock or credentials."""
    root = Path(root).resolve()
    stats = {'pending': 0, 'published': 0, 'oldest_pending': None, 'error': None}
    if sandboxed():
        return stats
    spool = root / '.notifications'
    if not spool.is_dir():
        return stats
    try:
        config = config or Config.load()
        if not config.enabled or config.role != 'publisher':
            return stats
        with locked(config, 'mail-notifications'):
            pending = []
            folders = real_tree(spool).iterdir() if notification_id is None else [notification_directory(root, notification_id)]
            for folder in folders:
                if not re.fullmatch(r'[0-9a-f]{64}', folder.name):
                    continue
                try:
                    if real_tree(folder / 'published.json').is_file():
                        continue
                    metadata = read_record(folder / 'notification.json')
                    if not metadata['sync']:
                        continue
                    stamp = metadata['created_at']
                    if not isinstance(stamp, str):
                        raise ValueError('Invalid notification time')
                    retry = folder / 'retry.json'
                    previous = read_record(retry) if retry.is_file() else {}
                    pending.append((previous.get('after', 0), stamp, folder, metadata, previous.get('error')))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    stats['error'] = str(exc)
            # Untried work precedes retries, then retry the least recently attempted.
            for after, stamp, folder, metadata, error in sorted(pending):
                if max_messages > 0 and after <= time.time():
                    max_messages -= 1
                    try:
                        _publish(root, folder, metadata, config)
                        stats['published'] += 1
                        continue
                    except Exception as exc:
                        error = str(exc)
                        with suppress(OSError, ValueError):
                            atomic_json(real_tree(folder / 'retry.json'), {'after': time.time() + 30, 'error': error})
                if error:
                    stats['error'] = error
                stats['pending'] += 1
                stats['oldest_pending'] = min(stamp, stats['oldest_pending'] or stamp)
    except (OSError, ValueError) as exc:
        stats['error'] = str(exc)
    return stats
