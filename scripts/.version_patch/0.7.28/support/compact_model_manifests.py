"""Compact model provenance against durable originals and update external build indexes."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path

from src.automation.artifact_exchange.core import Config, digest, locked
from src.automation.artifact_exchange.model_builds import INDEX, PENDING, archived_builds, load
from src.automation.version_patch import Context
from src.proj import Logger, PATH
from src.res.model.util.core.model_path import source_models
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_bytes, atomic_json, fsync_dir, real_tree
from src.shared.model_manifest import ModelManifest
from src.shared.model_provenance import metadata_path

__all__ = ['apply', 'verify']

REPORT = 'compacted-model-manifests.json'
MARKER = 'version-patch-0.7.28-001-manifest'


def _receipt(config, path, record=None):
    # A later genuine delivery can replace this indexed revision between attempts.
    revision = None if record is None else (record['package'], record['sequence'])
    key = sha256(json.dumps([str(path), revision]).encode()).hexdigest()
    return config.state / 'migrations/0.7.28-001/manifests' / f'{key}.json'


def _compact(ctx, config, path, relative, *, index=None):
    base = path.parent.parent
    name = path.relative_to(base).as_posix()
    record = None if index is None else index['files'].get(name)
    if index is not None and (not record or record['path'] != name):
        raise ValueError(f'Manifest missing from build index: {path}')
    receipt = _receipt(config, path, record)
    evidence = load(receipt)
    raw = path.read_bytes()
    current_sha = sha256(raw).hexdigest()
    manifest = ModelManifest(json.loads(raw))
    logical = manifest.artifact_digest()
    if evidence is None:
        if record and (record['sha256'] != current_sha or record['size'] != len(raw)):
            raise ValueError(f'Manifest differs from build index: {path}')
        backup = ctx.backup_dir / 'model-manifests' / relative.with_suffix('.json.gz')
        if index is not None:
            atomic_bytes(backup.with_name(INDEX), (base / INDEX).read_bytes())
        atomic_bytes(backup, gzip.compress(raw, compresslevel=3, mtime=0))
        evidence = {'path': str(path), 'backup': str(backup), 'artifacts': logical,
                    'before': len(raw), 'original_sha256': current_sha}
        atomic_json(receipt, evidence)
    if logical != evidence['artifacts']:
        raise ValueError(f'Model manifest approval checksum changed: {path}')
    if record and record['sha256'] not in (current_sha, evidence['original_sha256']):
        raise ValueError(f'Conflicting external manifest index: {path}')
    if not manifest.is_compact:
        if current_sha != evidence['original_sha256']:
            raise ValueError(f'Model manifest changed since backup: {path}')
        if index is not None:
            atomic_json(base / PENDING, MARKER)
        manifest.write(path)
        if ModelManifest.read(path).artifact_digest() != logical:
            atomic_bytes(path, raw)
            raise ValueError(f'Model manifest approval checksum changed: {path}')
    if index is not None and record is not None:
        updated = record | {'sha256': digest(path), 'size': path.stat().st_size}
        if record != updated:
            index['files'][name] = updated
            atomic_json(base / INDEX, index)
        if load(base / PENDING) == MARKER:
            (base / PENDING).unlink()
            fsync_dir(base)
    return evidence | {'after': path.stat().st_size}


def _external_paths(config):
    for base, index in archived_builds(config, pending=True):
        path = real_tree(metadata_path(base, 'model_manifest.json'))
        pending = load(base / PENDING)
        if pending == MARKER and not path.is_file():
            raise FileNotFoundError(path)
        if path.is_file():
            if pending is not None and pending != MARKER:
                raise ValueError(f'Finish the pending artifact delivery for {base}')
            yield path, index


def apply(ctx: Context) -> None:
    config = Config.load()
    report = {}
    for _, base, _ in source_models(PATH.model):
        manager = ModelLifecycle(base)
        path = real_tree(manager.manifest_file)
        if not path.is_file():
            continue
        with manager.lock():
            relative = path.relative_to(PATH.model)
            report[str(path)] = _compact(ctx, config, path, relative)
    with locked(config, 'receive'):
        for path, index in _external_paths(config):
            report[str(path)] = _compact(ctx, config, path, path.relative_to(config.results), index=index)
    # A missing source file after an interrupted attempt must not disappear from verification.
    for receipt in (config.state / 'migrations/0.7.28-001/manifests').glob('*.json'):
        original = Path(json.loads(real_tree(receipt).read_bytes())['path'])
        if original.is_relative_to(PATH.model) and str(original) not in report:
            raise FileNotFoundError(original)
    atomic_json(ctx.backup_dir / REPORT, report)
    Logger.stdout(f'Verified {len(report)} model manifests. '
                  f'Manifest bytes: {sum(row["before"] for row in report.values()):,} → '
                  f'{sum(row["after"] for row in report.values()):,}', vb_level=0)


def verify(ctx: Context) -> bool:
    config = Config.load()
    report = load(ctx.backup_dir / REPORT)
    if report is None:
        return False
    with locked(config, 'receive'):
        for path, index in _external_paths(config):
            base = path.parent.parent
            record = index['files'].get(path.relative_to(base).as_posix())
            if (str(path) not in report or not record or record['sha256'] != digest(path)
                    or record['size'] != path.stat().st_size or (base / PENDING).exists()):
                return False
        for name, evidence in report.items():
            path = real_tree(name)
            manifest = ModelManifest.read(path)
            if not manifest.is_compact or manifest.artifact_digest() != evidence['artifacts']:
                return False
    return True
