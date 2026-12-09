"""Versioned model-node provenance with shared effective training configurations."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .file_ops import atomic_bytes

__all__ = ['ModelManifest', 'json_digest']


def json_digest(value: object) -> str:
    """Hash the same canonical JSON used for historical lifecycle approvals."""
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


class ModelManifest:
    """Read legacy or compact manifests and persist only referenced configurations."""

    SCHEMA = 2
    STORAGE = "_storage"

    def __init__(self, document: object):
        if not isinstance(document, dict):
            raise ValueError('Expected a model manifest mapping')
        self.configs: dict[str, object] = {}
        self.nodes: dict[str, dict] = {}
        self.is_compact = self.STORAGE in document
        records = document.copy()
        if self.is_compact:
            storage = records.pop(self.STORAGE)
            if not isinstance(storage, dict) or storage.get('schema_version') != self.SCHEMA:
                raise ValueError('Unsupported model manifest schema')
            configs = storage.get('effective_configs')
            if not isinstance(configs, dict):
                raise ValueError('Invalid model manifest configuration registry')
            for key, effective in configs.items():
                if json_digest(effective) != key:
                    raise ValueError(f'Model manifest configuration failed its checksum: {key}')
            self.configs = configs
        for key, record in records.items():
            if not isinstance(key, str) or not isinstance(record, dict):
                raise ValueError(f'Invalid model manifest node: {key}')
            if 'effective_ref' in record:
                ref = record['effective_ref']
                if not isinstance(ref, str) or ref not in self.configs or 'effective' in record:
                    raise ValueError(f'Invalid effective configuration reference for node {key}')
            self.nodes[key] = record.copy()

    @classmethod
    def read(cls, path: Path) -> ModelManifest:
        try:
            with path.open(encoding='utf-8') as stream:
                return cls(json.load(stream))
        except FileNotFoundError:
            return cls({})

    def set_node(self, key: str, record: dict) -> None:
        node = record.copy()
        if 'effective' in node:
            effective = json.loads(json.dumps(node.pop('effective'), default=str))
            reference = json_digest(effective)
            self.configs.setdefault(reference, effective)
            node['effective_ref'] = reference
        self.nodes[key] = node

    def expanded_node(self, key: str) -> dict:
        node = self.nodes[key].copy()
        if 'effective_ref' in node:
            node['effective'] = self.configs[node.pop('effective_ref')]
        return node

    def artifact_digest(self) -> str:
        """Hash the original node map, independent of the physical file format."""
        checksum = sha256(b'{')
        for index, key in enumerate(sorted(self.nodes)):
            if index:
                checksum.update(b', ')
            member = json.dumps(key) + ': ' + json.dumps(self.expanded_node(key), sort_keys=True, default=str)
            checksum.update(member.encode())
        checksum.update(b'}')
        return checksum.hexdigest()

    def write(self, path: Path) -> None:
        for key, node in self.nodes.items():
            if 'effective' in node:
                self.set_node(key, node)
        referenced = {node['effective_ref'] for node in self.nodes.values() if 'effective_ref' in node}
        # Keep node keys top-level for deployed backup workers that only read weight hashes.
        storage = {'schema_version': self.SCHEMA,
                   'effective_configs': {key: self.configs[key] for key in sorted(referenced)}}
        document = {self.STORAGE: storage, **self.nodes}
        atomic_bytes(path, json.dumps(document, ensure_ascii=False, indent=2, default=str).encode())
