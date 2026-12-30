"""Persisted model properties and build identity shared with lightweight receivers."""
from __future__ import annotations
from contextlib import suppress
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile
import re

from .file_ops import fsync_dir, real_tree

__all__ = ['KINDS', 'PROPERTY_FILE', 'METADATA_PATHS', 'metadata_path', 'LOG_PHASES', 'model_id', 'read_properties', 'validate_build',
           'BUILD_NAME', 'write_properties']


KINDS = ('build', 'initial_training', 'resume_training', 'last_test')
# Released migration scripts use this historical wire path.
PROPERTY_FILE = 'logs/property.jsonl'
METADATA_PATHS = {Path(old).name: old for old in (
    PROPERTY_FILE, 'configs/schedule_source.json', 'configs/lifecycle.yaml',
    'snapshot/model_manifest.json', 'snapshot/evaluation_manifest.json',
    'metadata/hidden_sources.json', 'metadata/hidden_node_inputs.json', 'metadata/model_retirement.json',
)}
LOG_PHASES = ('train', 'test')
BUILD_NAME = re.compile(r'build[0-9]{8}\.[0-9]{6}\.[0-9]+')


def metadata_path(base: Path, name: str) -> Path:
    """Use the canonical path for new files and keep a legacy file authoritative until migrated."""
    canonical = base / 'metadata' / name
    # This server-only control must never join the exchanged METADATA_PATHS.
    if name == 'auto_update_pause.json':
        return canonical
    legacy = base / METADATA_PATHS[name]
    return legacy if not canonical.exists() and legacy.exists() else canonical


def model_id(row: Mapping) -> str:
    """Identify a model consistently in the receiver and its management clients."""
    return sha256(json.dumps([row.get('host'), row.get('model')]).encode()).hexdigest()


def read_properties(path):
    with suppress(FileNotFoundError):
        return {row['kind']: row for line in real_tree(path).read_text(encoding='utf-8').splitlines() if line.strip()
                for row in [json.loads(line)] if row['kind'] in KINDS}
    return {}


def validate_build(value):
    if (not isinstance(value, dict) or not BUILD_NAME.fullmatch(value.get('name', ''))
            or not re.fullmatch(r'[0-9a-f]{32}', value.get('fingerprint', ''))):
        raise ValueError('Invalid model build identity')
    return value


def write_properties(path, records):
    path = real_tree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            for kind in KINDS:
                if kind in records:
                    stream.write(json.dumps(records[kind], ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)
