"""Retain immutable logical notifications and SMTP decisions for retries and later publication."""
from __future__ import annotations

from contextlib import suppress
from datetime import datetime, timezone
from email import message_from_bytes, policy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.proj.util.script.task_context import CURRENT_TASK
from src.shared.artifact_config import Config
from src.shared.file_ops import atomic_bytes, atomic_json, file_sha256, fsync_dir, real_tree

__all__ = ['enabled', 'mail_metadata', 'publisher_wants_mail', 'notification_directory', 'read_record',
           'retain', 'record_smtp', 'retained_notification', 'retained_message', 'retained_attachment']


def enabled(owner, override=None):
    explicit = override if override is not None else getattr(owner, 'kwargs', {}).get('mail_sync')
    if explicit is None:
        return True
    if isinstance(explicit, str):
        return explicit.strip().lower() in ('true', 'yes', 'on', '1')
    return bool(explicit)


def mail_metadata(owner, notification_id=None):
    from src.shared.git import git_head

    return {
        'notification_id': notification_id or uuid4().hex, 'created_at': datetime.now(timezone.utc).isoformat(),
        'task': owner.task_name if owner is not None else 'script_mail',
        'status': owner.execution_status if owner is not None else 'unknown',
        'task_run_id': getattr(owner, 'task_run_id', None),
        'model_runs': getattr(owner, '_model_run_ids', []),
        'script': getattr(owner, '_script_entry', None), 'revision': git_head(),
        'started_at': owner.init_time.isoformat() if owner is not None else None,
        'finished_at': owner.end_time.isoformat() if owner is not None and hasattr(owner, 'end_time') else None,
        'source': owner.source if owner is not None else None,
        'artifact_ids': [r['id'] for r in getattr(owner, '_artifact_results', []) if r.get('id')],
        'smtp_status': 'unknown',
    }


def publisher_wants_mail(override=None):
    if not enabled(CURRENT_TASK.get(), override):
        return False
    try:
        config = Config.load()
        return config.enabled and config.role == 'publisher'
    except (OSError, ValueError, TypeError):
        return False


def notification_directory(root, notification_id):
    return Path(root).resolve() / '.notifications' / sha256(notification_id.encode()).hexdigest()


def retain(root, message, *, notification_id=None, override=None, main_task=False,
           smtp=True, task=None, volumes: tuple[Path, ...] | list[Path] = (),
           metadata_fields: dict[str, str] | None = None):
    """Commit an immutable logical message. SMTP callers keep their own retry policy."""
    from .mail_package import fingerprint, wire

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
        folder = real_tree(notification_directory(root, notification_id))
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
                    item.update(file=target.name, sha256=file_sha256(target))
                attachments.append(item)
            metadata.update(sync=enabled(owner, override), smtp_status='requested' if smtp else 'disabled',
                            fingerprint=signature, message_sha256=file_sha256(eml), originals=attachments,
                            volumes=[volume.name for volume in volumes])
            atomic_json(staging / 'notification.json', metadata)
            fsync_dir(staging)
            try:
                staging.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
                previous = read_record(folder / 'notification.json')
                if any(previous.get(key) != metadata[key] for key in ('fingerprint', 'originals', 'volumes')):
                    raise ValueError(f'Mail notification ID reused with different content: {notification_id}')
            fsync_dir(folder.parent)
        return notification_id
    except Exception as exc:
        from src.proj import Logger
        logger = getattr(owner, 'logger', None)
        error = f'[artifacts] Mail notification could not be retained: {exc}'
        if logger is not None:
            logger.warning(error, vb_level=0)
        else:
            Logger.warning(error)
        return None


def record_smtp(root, notification_id, status):
    if notification_id:
        folder = notification_directory(root, notification_id)
        # Failure to update the archive must not change SMTP acceptance semantics.
        with suppress(OSError, ValueError):
            if real_tree(folder).is_dir():
                atomic_json(folder / 'smtp.json', {'status': status})


def read_record(path):
    return json.loads(real_tree(path).read_text())


def retained_message(root, notification_id):
    """Read the original MIME for a retry, including notices queued by older code."""
    saved = retained_notification(root, notification_id)
    return saved[0] if saved else None


def retained_notification(root, notification_id):
    """Return the verified MIME and the original SMTP decision for an in-flight event."""
    folder = notification_directory(root, notification_id)
    try:
        metadata = read_record(folder / 'notification.json')
    except FileNotFoundError:
        return None
    contents = real_tree(folder / 'message.eml').read_bytes()
    if metadata['notification_id'] != notification_id or sha256(contents).hexdigest() != metadata['message_sha256']:
        raise ValueError('Mail notification identity or checksum mismatch')
    return message_from_bytes(contents, policy=policy.SMTP), metadata['smtp_status'] != 'disabled'


def retained_attachment(root: Path, notification_id: str, checksum: str) -> bool:
    """Confirm the attachment bytes reached the durable task notification."""
    from .mail_package import decoded

    folder = notification_directory(root, notification_id)

    def previously_delivered() -> bool:
        smtp = folder / 'smtp.json'
        return (folder / 'published.json').is_file() or (smtp.is_file() and read_record(smtp)['status'] == 'sent')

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
    for original in read_record(folder / 'notification.json')['originals']:
        name = original.get('file')
        if original.get('sha256') == checksum and isinstance(name, str) and re.fullmatch(r'[0-9]+', name):
            source = real_tree(folder / name)
            if source.is_file() and file_sha256(source) == checksum:
                return True
    return False
