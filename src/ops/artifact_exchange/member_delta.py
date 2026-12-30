"""Transfer mutable account and model members as verified byte deltas with exact repair."""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile

from src.shared.artifact_config import Config
from src.shared.file_ops import file_sha256 as digest, fsync_dir, real_tree
from .binary_delta import encode_delta, restore_delta
from .delta_repair import cache_root, notice
from .share import component, copy_frozen, RUNTIME_STATE

__all__ = ['prepare', 'MissingBaseError', 'production_eligible', 'validate', 'wire_path', 'restore', 'acknowledge']

_MIN = 64 * 1024
_LIMIT = 512 * 1024**2
_HEX = re.compile(r'[0-9a-f]{64}')


def _link(source: Path, dest: Path) -> None:
    """Share immutable private snapshots, never link to a live producer or the share."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        link = Path(tmp) / 'copy'
        try:
            os.link(source, link)
        except OSError:
            copy_frozen(source, link)
        os.replace(link, dest)
    fsync_dir(dest.parent)


def _build_receipts(config: Config, manifest: dict) -> Path:
    fingerprint = manifest['model_build']['fingerprint']
    return real_tree(RUNTIME_STATE.root(config.shared_root) / 'model_receipts' / component(manifest['host'])
                     / (fingerprint + '.json'))


def _model_bases(config: Config, manifest: dict) -> dict:
    path = _build_receipts(config, manifest)
    if path.is_file() and path.stat().st_size <= 1024**2:
        stored = RUNTIME_STATE.document(path) or {}
        return stored if stored.get('version') == 1 else {}
    return {}


class MissingBaseError(ValueError):
    """The sender has to supply the exact, unpatched member before installation."""


def production_eligible(path: str) -> bool:
    """Only stable report, configuration and account paths can reuse prior versions."""
    return path.endswith(('.tar', '.yaml', '.xlsx', '.pdf'))


def _eligible(item: dict, production: bool) -> bool:
    name = item['path']
    if production:
        return production_eligible(name)
    return not name.startswith(('logs/html/', 'html/', 'run_logs/', 'results/metrics/'))


def prepare(config: Config, manifest: dict, payload: Path, previous: dict, key: str, *,
            full: bool, eligible: frozenset[str] | None = None) -> None:
    """Keep manifest paths, sizes and digests canonical even when wire bytes differ."""
    production = manifest['category'] == 'production'
    cache = cache_root(config) / ('accounts' if production else manifest['model_build']['fingerprint'])
    ack = {} if production or full else _model_bases(config, manifest)
    for item in manifest['files']:
        name = item['path']
        if not _eligible(item, production):
            continue
        source = payload / name
        token = sha256(name.encode()).hexdigest()
        base = real_tree(cache / token)
        if not _MIN <= item['size'] <= _LIMIT:
            base.unlink(missing_ok=True)
            continue
        prior = previous.get(name)
        patch = payload.parent / 'delta.bin'
        allowed = name in eligible if eligible is not None else ack.get(token) == prior
        encoded = (allowed and not full and prior and base.is_file() and digest(base) == prior
                   and encode_delta(base, source, patch))
        _link(source, base)
        if encoded:
            # Keep exactly this frozen result until the receiver commits the packet.
            backup = payload.parent / 'recovery' / item['sha256']
            _link(source, real_tree(backup))
            item['delta'] = {'base': prior, 'sha256': digest(patch), 'size': patch.stat().st_size}
            manifest['delta_key'] = key
            os.replace(patch, source)


def validate(config: Config, manifest: dict, manifest_size: int) -> bool:
    """Validate logical sizes and patch identities before any receipt or installation."""
    patches = [item for item in manifest['files'] if 'delta' in item]
    if not patches and 'delta_key' not in manifest:
        return False
    production = manifest['category'] == 'production'
    key = manifest.get('delta_key')
    if (not patches or not isinstance(key, str) or not _HEX.fullmatch(key)
            or not (production or 'model_build' in manifest) or manifest.get('adopt_legacy')
            or manifest['schema_version'] != 2):
        raise ValueError('Invalid member delta scope')
    if (any(type(f['size']) is not int or f['size'] < 0 for f in manifest['files'])
            or sum(f['size'] for f in manifest['files']) + manifest_size > config.max_bytes):
        raise ValueError('Reconstructed archive exceeds configured limits')
    for item in patches:
        delta = item['delta']
        if (not _eligible(item, production) or not isinstance(delta, dict)
                or set(delta) != {'sha256', 'base', 'size'} or type(delta['size']) is not int
                or not _MIN <= item['size'] <= _LIMIT or not 0 < delta['size'] < item['size']
                or not all(isinstance(h, str) and _HEX.fullmatch(h)
                           for h in (delta['base'], delta['sha256'], item['sha256']))):
            raise ValueError('Invalid member delta metadata')
    return True


def wire_path(item: dict) -> str:
    """Use a distinct namespace so a legacy receiver always retains a delta packet."""
    return ('delta/' if 'delta' in item else 'payload/') + item['path']


def acknowledge(config: Config, manifest: dict, archive_hash: str, target: Path) -> None:
    if 'model_build' in manifest and target.is_dir():
        # Acknowledgement follows the build index, not arrival order. A stale
        # packet cannot make an older file eligible for the next delta.
        candidates = [f for f in manifest['files'] if _eligible(f, False) and _MIN <= f['size'] <= _LIMIT]
        if candidates:
            index = RUNTIME_STATE.document(target / 'build.json') or {}
            bases = _model_bases(config, manifest)
            bases['version'] = 1
            for item in candidates:
                current = index.get('files', {}).get(item['path'], {})
                if current.get('sha256') == item['sha256']:
                    bases[sha256(item['path'].encode()).hexdigest()] = item['sha256']
            RUNTIME_STATE.publish_json(_build_receipts(config, manifest), bases)
    if 'delta_key' in manifest:
        notice(config, manifest, archive_hash, 'received.json')


def restore(config: Config, manifest: dict, archive_hash: str, item: dict, target: Path, path: Path) -> None:
    """Expand a verified wire member privately, before any build mutation."""
    delta = item['delta']
    size = item['size']
    prior = real_tree(target)
    old = digest(prior) if prior.is_file() else None
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        expanded = Path(tmp) / 'expanded'
        if old == item['sha256']:  # A previous receive stopped during commit.
            copy_frozen(prior, expanded)
        elif old == delta['base']:
            restore_delta(prior, path, expanded, size)
        else:
            folder = notice(config, manifest, archive_hash, item['sha256'] + '.request.json')
            full = real_tree(folder / item['sha256'])
            if not full.is_file() or full.stat().st_size != size:
                raise MissingBaseError('Member base unavailable, requested full members and retained the packet')
            copy_frozen(full, expanded)
        if expanded.stat().st_size != size or digest(expanded) != item['sha256']:
            raise ValueError('Reconstructed member checksum mismatch')
        os.replace(expanded, path)
