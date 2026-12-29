"""Compatibility import for src.res.portfolio.optimizer.interpreter.parser."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.interpreter import parser as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.interpreter.parser import (
        parse_config_equity,
        parse_config_benchmark,
        parse_config_utility,
        parse_config_pool,
        parse_config_induspool,
        parse_config_industry,
        parse_config_range,
        parse_config_limitation,
        parse_config_bound,
        parse_config_board,
        parse_config_component,
        parse_config_turnover,
        parse_config_short,
        parse_config_style,
    )

__all__ = [
    'parse_config_equity',
    'parse_config_benchmark',
    'parse_config_utility',
    'parse_config_pool',
    'parse_config_induspool',
    'parse_config_industry',
    'parse_config_range',
    'parse_config_limitation',
    'parse_config_bound',
    'parse_config_board',
    'parse_config_component',
    'parse_config_turnover',
    'parse_config_short',
    'parse_config_style',
]

sys.modules[__name__] = _implementation
