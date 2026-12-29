"""Compatibility import for src.res.portfolio.optimizer.interpreter.input_creator."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.interpreter import input_creator as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.interpreter.input_creator import (
        create_input_eq,
        create_input_benchmark,
        create_input_initial,
        create_input_bnd_con,
        create_input_lin_con,
        create_input_turn_con,
        create_input_cov_con,
        create_input_short_con,
        append_bound_weight,
        append_bound_pool,
        append_bound_induspool,
        append_bound_limit,
        append_bound_range,
        append_linear_equity,
        append_linear_induspool,
        append_linear_board,
        append_linear_industry,
        append_linear_style,
        append_linear_component,
    )

__all__ = [
    'create_input_eq',
    'create_input_benchmark',
    'create_input_initial',
    'create_input_bnd_con',
    'create_input_lin_con',
    'create_input_turn_con',
    'create_input_cov_con',
    'create_input_short_con',
    'append_bound_weight',
    'append_bound_pool',
    'append_bound_induspool',
    'append_bound_limit',
    'append_bound_range',
    'append_linear_equity',
    'append_linear_induspool',
    'append_linear_board',
    'append_linear_industry',
    'append_linear_style',
    'append_linear_component',
]

sys.modules[__name__] = _implementation
