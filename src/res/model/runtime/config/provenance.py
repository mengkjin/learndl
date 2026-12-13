"""Record which configuration layer supplied each effective parameter."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.proj import Base

__all__ = ['ConfigOrigin', 'ConfigTrace']


@dataclass(frozen=True)
class ConfigOrigin:
    layer: str
    file: str | None = None
    adjusted_by: str | None = None

    @classmethod
    def from_file(cls, layer: str, file: Path | None) -> ConfigOrigin:
        return cls(layer, str(file) if file is not None else None)


class ConfigTrace:
    """Apply existing FlattenDict merge rules and keep provenance outside the model files."""

    def __init__(self, params: Base.FlattenDict, origin: ConfigOrigin):
        self.origins = dict.fromkeys(params.keys(), origin)

    def origin(self, key: str) -> ConfigOrigin:
        return self.origins.get(key, ConfigOrigin('runtime'))

    def overlay(
        self, params: Base.FlattenDict, values: Base.FlattenDict | dict[str, Any],
        origin: ConfigOrigin, *, relevant_only: bool = True, replace: str | None = None,
        preserve: Collection[str] = (),
    ) -> None:
        if replace is not None:
            for key in tuple(params.keys()):
                if key == replace or key.startswith(replace + '.'):
                    del params.flattened[key]
                    self.origins.pop(key, None)
        flattened = params.flatten_dict(values, keep_nested=params.keep_nested)
        accepted = {key: value for key, value in flattened.items()
                    if key not in preserve and (not relevant_only or key in params.flattened)}
        self.origins.update(dict.fromkeys(accepted, origin))
        params.flattened.update(accepted)

    def normalize(self, before: Base.FlattenDict, after: Base.FlattenDict, reason: str) -> None:
        for key, value in after.items():
            if key not in before.flattened or repr(before[key]) != repr(value):
                original = self.origin(key)
                self.origins[key] = ConfigOrigin(original.layer, original.file, reason)

    def describe(
        self, params: Mapping[str, Any], *, runtime_only: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        entries = {}
        for key, value in params.items():
            origin = self.origins.get(key, ConfigOrigin(runtime_only or 'runtime'))
            entries[key] = {'value': deepcopy(value), **asdict(origin)}
        return entries
