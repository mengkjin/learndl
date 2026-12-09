"""Compact source model manifests while retaining their original approval evidence."""
from __future__ import annotations

import gzip
import json

from src.automation.version_patch import Context
from src.proj import Logger, PATH
from src.res.model.util.core.model_path import source_models
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_bytes, atomic_json, real_tree
from src.shared.model_manifest import ModelManifest

__all__ = ['apply', 'verify']

REPORT = 'compacted-model-manifests.json'


def apply(ctx: Context) -> None:
    report = {}
    for _, base, _ in source_models(PATH.model):
        manager = ModelLifecycle(base)
        path = real_tree(manager.manifest_file)
        if not path.is_file():
            continue
        with manager.lock():
            original = path.read_bytes()
            manifest = ModelManifest(json.loads(original))
            if manifest.is_compact:
                continue
            checksum = manifest.artifact_digest()
            relative = path.relative_to(PATH.model)
            backup = ctx.backup_dir / 'model-manifests' / relative.with_suffix('.json.gz')
            atomic_bytes(backup, gzip.compress(original, compresslevel=3, mtime=0))
            manifest.write(path)
            if ModelManifest.read(path).artifact_digest() != checksum:
                atomic_bytes(path, original)
                raise ValueError(f'Model manifest approval checksum changed: {path}')
            report[relative.as_posix()] = {'artifacts': checksum, 'before': len(original), 'after': path.stat().st_size}
    atomic_json(ctx.backup_dir / REPORT, report)
    Logger.stdout(f'Compacted {len(report)} model manifests. '
                  f'Manifest bytes: {sum(row["before"] for row in report.values()):,} → '
                  f'{sum(row["after"] for row in report.values()):,}', vb_level=0)


def verify(ctx: Context) -> bool:
    report = json.loads((ctx.backup_dir / REPORT).read_text())
    for _, base, _ in source_models(PATH.model):
        path = real_tree(ModelLifecycle(base).manifest_file)
        if not path.is_file():
            continue
        manifest = ModelManifest.read(path)
        if not manifest.is_compact:
            return False
        if (record := report.get(path.relative_to(PATH.model).as_posix())) and manifest.artifact_digest() != record['artifacts']:
            return False
    return all((PATH.model / relative).is_file() for relative in report)
