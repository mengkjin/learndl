"""Read build metadata and share a reentrant directory lock across model operations."""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import local
from typing import Any

import portalocker
import yaml

from src.shared.model_provenance import METADATA_PATHS, metadata_path

__all__ = ['BuildState', 'read_state']


def read_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected mapping: {path}')
    return value


class BuildState:
    """Physical state and registration checks used by both model paths and lifecycle policy."""

    _locks = local()

    def __init__(self, base: Path):
        self.base = Path(base)
        self.file = metadata_path(self.base, 'lifecycle.yaml')
        self.target_file = self.base / 'configs/production.yaml'
        self.manifest_file = metadata_path(self.base, 'model_manifest.json')

    @property
    def state(self) -> dict[str, Any]:
        state = read_state(self.file)
        if state.get('stage') == 'production' and not self.is_registered():
            return state | {'stage': 'exploration', 'budget': state.get('budget', {}) | {'enabled': False, 'mode': 'full'}}
        return state

    def is_registered(self) -> bool:
        return any(row['base'] == str(self.base) for row in self.registrations())

    @contextmanager
    def lock(self, *, existing_only: bool = False) -> Iterator[None]:
        # Daily repair and its synchronous trainer share the same model directory.
        owned = self._locks.__dict__.setdefault('owned', set())
        key = (os.getpid(), self.base.resolve())
        if key in owned:
            yield
            return
        if not existing_only:
            self.base.mkdir(parents=True, exist_ok=True)
        with portalocker.Lock(str(self.base / '.lifecycle.lock'), timeout=0):
            owned.add(key)
            try:
                yield
            finally:
                owned.remove(key)

    @classmethod
    def approved_path(cls, path, *, registered: bool = False):
        """Select the exact configured identity, including its optional directory index."""
        manager = cls(path.base)
        listed = manager.is_registered()
        if registered and not listed:
            raise ValueError(f'Model is not registered in prediction: {path.full_name}')
        state = manager.state
        if listed:
            updating = state.get('update_in_place') and state.get('status') in ('updating', 'failed', 'cycle_paused')
            awaiting_acceptance = (registered and state and not state.get('legacy')
                                   and (state.get('stage') != 'production' or state.get('status') == 'needs_training'))
            if updating or awaiting_acceptance:
                raise ValueError(f'Production update has not passed acceptance: {path.full_name}')
        return path

    @classmethod
    def registrations(cls) -> list[dict[str, Any]]:
        from src.proj import Const
        from src.res.model.core.directory import ModelDirectory
        strategy = Const.Model.strategies
        entries = {}
        for entry in strategy.get('prediction', {}).values():
            name = entry['name']
            path = ModelDirectory(name)
            if path.is_short_test:
                raise ValueError(f'Cannot register a short test for prediction: {name}')
            options = strategy.get('lifecycle', {}).get(name, {})
            entries[str(path.base)] = {'name': name, 'base': str(path.base), 'stage': 'production',
                                       **{key: options[key] for key in ('start', 'end') if key in options}}
        return list(entries.values())

    def portable_files(self) -> list[Path]:
        """Include approval aliases and provenance in the existing archive transport."""
        from src.res.model.core.directory import ModelDirectory
        roots = [self.base]
        if origin := self.state.get('origin_model'):
            roots.append(ModelDirectory(origin).base)
        files = []
        for root in roots:
            files.extend(root.joinpath('configs').glob('*.yaml'))
            files.extend(path for path in (
                *(metadata_path(root, name) for name in METADATA_PATHS),
                root / 'logs/lifecycle.jsonl') if path.is_file())
        return sorted(set(files))
