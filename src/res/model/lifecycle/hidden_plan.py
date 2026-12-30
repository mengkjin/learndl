"""Resolve and hold the exact hidden builds across checkpoint selection and data reads."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

from .hidden_provenance import checkpoint
from .hidden_source import HiddenSource, hold_hidden_sources, resolve_hidden_sources

if TYPE_CHECKING:
    import numpy as np

    from src.res.model.config.config import ModelConfig
    from src.res.model.core.model_path import ModelPath

__all__ = ['HiddenInput', 'locked_hidden_inputs']


class _CheckpointProvider(Protocol):
    @property
    def bound_hidden_source(self) -> HiddenSource | None: ...

    @cached_property
    def model_dates(self) -> np.ndarray: ...


@dataclass(frozen=True)
class HiddenInput:
    key: str
    source: HiddenSource
    model: ModelPath
    index: int

    def select(self, predictor: _CheckpointProvider, model_date: int, *, phase: str) -> int:
        source = predictor.bound_hidden_source
        if source is None:  # Unbound representations have no provenance record.
            dates = predictor.model_dates
            return int(dates[dates <= model_date][-1])
        if source is not self.source:
            raise ValueError(f'Hidden predictor for {self.key} does not use the locked source')
        return checkpoint(self.model, source, model_date, phase=phase, index=self.index)


@contextmanager
def locked_hidden_inputs(config: ModelConfig, keys: Sequence[str], *, phase: str) -> Iterator[list[HiddenInput]]:
    """Keep all locks held until the caller has finished consuming the selected builds."""
    sources = config.value_dict.get('hidden_sources')
    if sources is None:
        sources = resolve_hidden_sources(config.base_path, config.input_hidden_types, phase=phase)
    with hold_hidden_sources(config.base_path, sources, phase=phase):
        yield [HiddenInput(key, source, config.base_path, index)
               for index, (key, source) in enumerate(zip(keys, sources, strict=True), start=1)]
