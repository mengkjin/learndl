"""Require a confirmed baseline for mutable production files and explicit account resumption."""
from __future__ import annotations

from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

from src.shared.artifact_config import Config
from src.shared.file_ops import real_tree
from . import member_delta
from .share import RUNTIME_STATE, component

__all__ = ['RESUMED', 'prepare_production', 'acknowledge_production']

RESUMED: ContextVar[frozenset[str]] = ContextVar('resumed_accounts', default=frozenset())


def _receipt(config: Config, host: str, name: str) -> Path:
    key = sha256(name.encode()).hexdigest()
    return real_tree(RUNTIME_STATE.root(config.shared_root) / 'production_receipts' / component(host) / (key + '.json'))


def prepare_production(config: Config, manifest: dict, payload: Path, key: str) -> None:
    """Only explicitly resumed accounts can reference an acknowledged base. Rebuilds stay full."""
    names = [item['path'] for item in manifest['files'] if member_delta.production_eligible(item['path'])]
    if not names:
        return
    previous = {}
    for name in names:
        if not name.endswith('.tar') or name.removeprefix('production/') in RESUMED.get():
            receipt = _receipt(config, config.source_host, name)
            if receipt.is_file() and receipt.stat().st_size <= 512 and (ack := RUNTIME_STATE.document(receipt)):
                previous[name] = ack.get('base_v1')
    member_delta.prepare(config, manifest, payload, previous, key, full=False, eligible=frozenset(previous))


def acknowledge_production(config: Config, manifest: dict, files: list[dict]) -> None:
    """Advertise support only after the native account and its private receipt have committed."""
    for item in files:
        if member_delta.production_eligible(item['path']) and item['action'] in ('installed', 'identical'):
            path = _receipt(config, manifest['host'], 'production/' + item['path'])
            current = RUNTIME_STATE.document(path) if path.is_file() and path.stat().st_size <= 512 else None
            if not current or type(current.get('mtime_ns')) is not int or current['mtime_ns'] <= item['mtime_ns']:
                RUNTIME_STATE.publish_json(path, {'base_v1': item['sha256'], 'mtime_ns': item['mtime_ns']})
