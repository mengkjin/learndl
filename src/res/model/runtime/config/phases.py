"""Validate schedule-defined training phases and scale their budgets for short runs."""
from __future__ import annotations

from math import isfinite
from typing import Literal, NotRequired, TypedDict

__all__ = ['PhaseOptions', 'uses_global2top', 'validate_phase_plan', 'limit_phase_budget']


class PhaseOptions(TypedDict):
    """One schedule entry. Unspecified convergence rules come from the model."""

    name: str
    max_epochs: int
    min_epochs: NotRequired[int]
    patience: NotRequired[int | None]
    min_delta: NotRequired[float]
    init_from: NotRequired[Literal['previous_best', 'last']]
    optimizer: NotRequired[Literal['reset', 'keep']]
    lr_multiplier: NotRequired[float]


def uses_global2top(special: dict[str, bool], module: str, name: str) -> bool:
    """Match the legacy opt-in rules for the Global2Top callback."""
    return bool(special.get('global2top') or module.endswith('_global2top') or name.endswith('_global2top'))


def validate_phase_plan(phases: object) -> None:
    """Check schedule syntax. The instantiated network validates its own supported phases."""
    if not isinstance(phases, list) or not phases:
        raise ValueError('train.phases must be a non-empty list of phase mappings')
    allowed = PhaseOptions.__annotations__.keys()
    for index, phase in enumerate(phases):
        prefix = f'train.phases[{index}]'
        if not isinstance(phase, dict):
            raise ValueError(f'{prefix} must be a mapping')
        if extra := set(phase) - allowed:
            raise ValueError(f'{prefix} has unknown options {sorted(map(str, extra))}')
        name = phase.get('name')
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(f'{prefix}.name must be a non-empty, trimmed string')
        for key in ('max_epochs', 'min_epochs', 'patience'):
            value = phase.get(key)
            if (key == 'min_epochs' and key not in phase) or (key == 'patience' and value is None):
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{prefix}.{key} must be a positive integer')
        if phase.get('min_epochs', 1) > phase['max_epochs']:
            raise ValueError(f'{prefix}.min_epochs exceeds max_epochs')
        for key in ('lr_multiplier', 'min_delta'):
            value = phase.get(key, 1)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value < 0 or (key == 'lr_multiplier' and value == 0)):
                raise ValueError(f'{prefix}.{key} must be finite and '
                                 + ('positive' if key == 'lr_multiplier' else 'nonnegative'))
        if index == 0 and 'init_from' in phase:
            raise ValueError(f'{prefix}.init_from cannot reference a previous phase')
        if phase.get('init_from', 'previous_best') not in ('previous_best', 'last'):
            raise ValueError(f'{prefix}.init_from must be previous_best or last')
        if phase.get('optimizer', 'reset') not in ('reset', 'keep'):
            raise ValueError(f'{prefix}.optimizer must be reset or keep')
        if phase.get('optimizer') == 'keep' and (index == 0 or phase.get('lr_multiplier', 1) != 1):
            raise ValueError(f'{prefix}.optimizer=keep requires a previous phase and lr_multiplier=1')


def limit_phase_budget(phases: list[PhaseOptions], max_epoch: int) -> list[PhaseOptions]:
    """Allocate a reduced lifecycle budget proportionally with at least one epoch per phase."""
    total = sum(phase['max_epochs'] for phase in phases)
    if total <= max_epoch:
        return phases
    if max_epoch < len(phases):
        raise ValueError('train.max_epoch must allow at least one epoch for each entry of train.phases')
    limited: list[PhaseOptions] = []
    remaining = max_epoch
    for index, phase in enumerate(phases):
        requested = phase['max_epochs']
        available = remaining - (len(phases) - index - 1)
        epochs = min(available, max(1, round(remaining * requested / total)))
        row = phase.copy()
        row['max_epochs'] = epochs
        if 'min_epochs' in phase:
            row['min_epochs'] = min(phase['min_epochs'], epochs)
        limited.append(row)
        remaining -= epochs
        total -= requested
    return limited
