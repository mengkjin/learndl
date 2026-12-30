"""Deliver successful daily-update CSV attachments from the local mail archive."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from src.shared.file_ops import atomic_bytes, atomic_json, real_tree

from src.shared.artifact_config import Config
from src.shared.file_ops import file_sha256 as digest
from .core import received_batches
from .manifest import safe_path

__all__ = ['deliver']

_NAME = re.compile(r'trading_ports\.([0-9]{8})\.csv')


def _attachments(config: Config, folder: Path, manifest: dict):
    inventory = {item['path']: item for item in manifest['files']}
    metadata_file = real_tree(folder / 'mail/mail.json')
    raw = metadata_file.read_bytes()
    if sha256(raw).hexdigest() != inventory['mail/mail.json']['sha256']:
        raise ValueError('Mail metadata checksum mismatch')
    metadata = json.loads(raw)
    created = datetime.fromisoformat(metadata['created_at'])
    if created.tzinfo is None:
        raise ValueError('Mail creation time is missing a timezone')
    version = created.astimezone(timezone.utc).isoformat(timespec='microseconds') + '__' + manifest['id']
    for attachment in metadata['attachments']:
        name = attachment['name']
        match = _NAME.fullmatch(name)
        if match is None or match[1] < config.trading_ports_mail_since:
            continue
        relative = safe_path(attachment['file'])
        if len(relative.parts) != 2 or relative.parts[0] != 'attachments':
            raise ValueError(f'Invalid CSV attachment path for {name}')
        member = Path('mail') / relative
        expected = inventory[member.as_posix()]
        yield name, version, (folder / member, expected['sha256'], expected['size'])


def deliver(config: Config, target: Path):
    """Reconcile committed mail under the receiver lock and record delivered versions."""
    ledger = real_tree(config.state / 'trading_ports_mail.json')
    identity = {'host': config.trading_ports_mail_host, 'target': str(target)}
    previous = json.loads(ledger.read_text()) if ledger.exists() else {}
    delivered: dict[str, str] = previous['versions'] if previous.get('destination') == identity else {}
    newest: dict[str, tuple[str, list[tuple[Path, str, int]]]] = {}
    output = []
    for folder, manifest in received_batches(config, 'mail_archive'):
        if (manifest['host'] != config.trading_ports_mail_host or manifest['task'] != 'daily_update'
                or manifest['status'] != 'Success'):
            continue
        try:
            for name, version, member in _attachments(config, folder, manifest):
                if version <= delivered.get(name, ''):
                    continue
                if name not in newest or version > newest[name][0]:
                    newest[name] = version, []
                if version == newest[name][0]:
                    newest[name][1].append(member)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            output.append({'status': 'failed', 'file': str(folder), 'error': str(exc)})

    for name, (version, members) in sorted(newest.items()):
        path = target / name
        try:
            if len({(checksum, size) for _, checksum, size in members}) != 1:
                raise ValueError('Conflicting copies of the CSV in one notification')
            source, checksum, size = members[0]
            data = real_tree(source).read_bytes()
            if len(data) != size or sha256(data).hexdigest() != checksum:
                raise ValueError('CSV attachment checksum mismatch')
            real_tree(path)
            if not target.is_dir():
                raise FileNotFoundError(f'Trading ports input folder is unavailable: {target}')
            if path.exists() and not path.is_file():
                raise ValueError(f'Trading ports destination is not a regular file: {path}')
            unchanged = path.exists() and digest(path) == checksum
            if not unchanged:
                atomic_bytes(path, data)
            atomic_json(ledger, {'destination': identity, 'versions': delivered | {name: version}})
            delivered[name] = version
            output.append({'status': 'trading_ports_unchanged' if unchanged else 'trading_ports_delivered',
                           'target': str(path)})
        except (OSError, ValueError) as exc:
            output.append({'status': 'failed', 'file': str(path), 'error': str(exc)})
    return output
