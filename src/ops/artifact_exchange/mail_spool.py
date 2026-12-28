"""Durable logical mail notifications consumed by the server mail worker."""
from __future__ import annotations

__all__ = ['retain', 'retained_message', 'retained_notification', 'retained_attachment',
           'record_smtp', 'deliver_pending', 'publisher_wants_mail']

import json
import os
import re
import shutil
import time
from contextlib import suppress
from email import message_from_bytes, policy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from src.shared.file_ops import atomic_bytes, atomic_json, fsync_dir, real_tree

from .core import Config, digest, locked, sandboxed
from .mail_archive import enabled, mail_metadata, publish_archive


def publisher_wants_mail(override=None):
    from .research import CURRENT_TASK

    if not enabled(CURRENT_TASK.get(), override):
        return False
    try:
        config = Config.load()
        return config.enabled and config.role == 'publisher'
    except (OSError, ValueError, TypeError):
        return False


def _directory(root, notification_id):
    return Path(root).resolve() / '.notifications' / sha256(notification_id.encode()).hexdigest()


def retain(root, message, *, notification_id=None, override=None, main_task=False,
           smtp=True, task=None, volumes: tuple[Path, ...] | list[Path] = (),
           metadata_fields: dict[str, str] | None = None):
    """Commit an immutable logical message. SMTP callers keep their own retry policy."""
    from src.proj.util.web.mail_package import fingerprint, wire

    from .research import CURRENT_TASK, delivery_log

    owner = CURRENT_TASK.get()
    try:
        if main_task and notification_id is None:
            notification_id = getattr(owner, 'task_run_id', None)
        metadata = mail_metadata(owner, notification_id)
        if task is not None:
            metadata['task'] = task
        if metadata_fields:
            metadata.update({key: metadata_fields[key] for key in ('task', 'mail_type', 'status') if key in metadata_fields})
        notification_id = metadata['notification_id']
        folder = real_tree(_directory(root, notification_id))
        signature = fingerprint(message, normalize_body_newlines=True, normalize_header_folding=True)
        originals: list[tuple[str, Path | str]] = list(getattr(owner, '_mail_original', ())) if main_task else []
        originals.extend((volume.name, volume) for volume in volumes)
        folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with TemporaryDirectory(dir=folder.parent, prefix='.stage-') as work:
            staging = Path(work) / 'notification'
            staging.mkdir(mode=0o700)
            eml = staging / 'message.eml'
            atomic_bytes(eml, wire(message))
            attachments = []
            for index, (name, original) in enumerate(originals):
                item = {'name': name}
                if isinstance(original, Path):
                    target = staging / str(index)
                    with original.open('rb') as source, target.open('xb') as output:
                        shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
                    item.update(file=target.name, sha256=digest(target))
                attachments.append(item)
            metadata.update(sync=enabled(owner, override), smtp_status='requested' if smtp else 'disabled',
                            fingerprint=signature, message_sha256=digest(eml), originals=attachments,
                            volumes=[volume.name for volume in volumes])
            atomic_json(staging / 'notification.json', metadata)
            fsync_dir(staging)
            try:
                staging.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
                previous = _read(folder / 'notification.json')
                if any(previous.get(key) != metadata[key] for key in ('fingerprint', 'originals', 'volumes')):
                    raise ValueError(f'Mail notification ID reused with different content: {notification_id}')
            fsync_dir(folder.parent)
        return notification_id
    except Exception as exc:
        delivery_log(f'Mail notification could not be retained: {exc}', failed=True, owner=owner)
        return None


def record_smtp(root, notification_id, status):
    if notification_id:
        folder = _directory(root, notification_id)
        # Failure to update the archive must not change SMTP acceptance semantics.
        with suppress(OSError, ValueError):
            if real_tree(folder).is_dir():
                atomic_json(folder / 'smtp.json', {'status': status})


def _read(path):
    return json.loads(real_tree(path).read_text())


def retained_message(root, notification_id):
    """Read the original MIME for a retry, including notices queued by older code."""
    saved = retained_notification(root, notification_id)
    return saved[0] if saved else None


def retained_notification(root, notification_id):
    """Return the verified MIME and the original SMTP decision for an in-flight event."""
    folder = _directory(root, notification_id)
    try:
        metadata = _read(folder / 'notification.json')
    except FileNotFoundError:
        return None
    contents = real_tree(folder / 'message.eml').read_bytes()
    if metadata['notification_id'] != notification_id or sha256(contents).hexdigest() != metadata['message_sha256']:
        raise ValueError('Mail notification identity or checksum mismatch')
    return message_from_bytes(contents, policy=policy.SMTP), metadata['smtp_status'] != 'disabled'


def retained_attachment(root: Path, notification_id: str, checksum: str) -> bool:
    """Confirm the attachment bytes reached the durable task notification."""
    from src.proj.util.web.mail_package import decoded

    folder = _directory(root, notification_id)

    def previously_delivered() -> bool:
        smtp = folder / 'smtp.json'
        return (folder / 'published.json').is_file() or (smtp.is_file() and _read(smtp)['status'] == 'sent')

    try:
        saved = retained_notification(root, notification_id)
    except (FileNotFoundError, ValueError):
        # Preserve ambiguous already-delivered mail for reconciliation.
        if previously_delivered():
            raise
        return False
    if saved is None:
        if previously_delivered():
            raise ValueError(f'Retained attachment cannot be verified for delivered notification {notification_id}')
        return False
    message, _ = saved
    for part in message.walk():
        if part.get_filename() and (payload := decoded(part)) is not None and sha256(payload).hexdigest() == checksum:
            return True
    for original in _read(folder / 'notification.json')['originals']:
        name = original.get('file')
        if original.get('sha256') == checksum and isinstance(name, str) and re.fullmatch(r'[0-9]+', name):
            source = real_tree(folder / name)
            if source.is_file() and digest(source) == checksum:
                return True
    return False


def _publish(root, folder, metadata, config):
    if folder != _directory(root, metadata['notification_id']):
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
        metadata['smtp_status'] = _read(smtp)['status']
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
            folders = real_tree(spool).iterdir() if notification_id is None else [_directory(root, notification_id)]
            for folder in folders:
                if not re.fullmatch(r'[0-9a-f]{64}', folder.name):
                    continue
                try:
                    if real_tree(folder / 'published.json').is_file():
                        continue
                    metadata = _read(folder / 'notification.json')
                    if not metadata['sync']:
                        continue
                    stamp = metadata['created_at']
                    if not isinstance(stamp, str):
                        raise ValueError('Invalid notification time')
                    retry = folder / 'retry.json'
                    previous = _read(retry) if retry.is_file() else {}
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
