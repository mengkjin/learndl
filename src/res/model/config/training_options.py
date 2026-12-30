"""Shared validation of exploration settings for schedules, worklists and direct training."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, TypedDict, cast

__all__ = ['TrainingOptions', 'training_options']


class TrainingOptions(TypedDict, total=False):
    mode: Literal['auto', 'quick', 'sparse', 'full']
    step: int
    window: int
    max_epoch: int


def training_options(mode: str | None = None, options: Mapping[str, object] | None = None) -> TrainingOptions:
    """Validate exploration controls shared by scripts, worklists and configuration."""
    if options is not None and not isinstance(options, Mapping):
        raise ValueError('lifecycle options must be a mapping')
    result = dict(options or {})
    unknown = set(result) - TrainingOptions.__annotations__.keys()
    if unknown:
        raise ValueError(f'Unknown lifecycle training options: {sorted(unknown)}')
    if mode is not None and mode != 'auto':
        if 'mode' in result and result['mode'] != mode:
            raise ValueError('Conflicting training_mode and lifecycle.mode')
        result['mode'] = mode
    if 'mode' in result and result['mode'] not in ('auto', 'quick', 'sparse', 'full'):
        raise ValueError('Training mode must be auto, quick, sparse or full')
    for key in ('step', 'max_epoch', 'window'):
        value = result.get(key)
        if key in result and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f'lifecycle.{key} must be a positive integer')
    return cast(TrainingOptions, result)
