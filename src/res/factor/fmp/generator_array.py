"""Compatibility import for src.res.portfolio.construction.generator_array."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.construction import generator_array as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.construction.generator_array import (
        GeneratorBackend,
        BLOCK_DAYS,
        UnsupportedGenerator,
        Position,
        Quotes,
        Selection,
        descending_order,
        prepare_selection,
        select,
        matching,
        weighted_return,
        evolve,
        turnover,
        account_step,
        from_port,
        Inputs,
        validate_group,
        generate_arrays,
        account_arrays,
        publish,
        run_generator,
    )

__all__ = [
    'GeneratorBackend',
    'BLOCK_DAYS',
    'UnsupportedGenerator',
    'Position',
    'Quotes',
    'Selection',
    'descending_order',
    'prepare_selection',
    'select',
    'matching',
    'weighted_return',
    'evolve',
    'turnover',
    'account_step',
    'from_port',
    'Inputs',
    'validate_group',
    'generate_arrays',
    'account_arrays',
    'publish',
    'run_generator',
]

sys.modules[__name__] = _implementation
