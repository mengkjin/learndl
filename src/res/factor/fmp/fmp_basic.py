"""Compatibility import for src.res.portfolio.construction.fmp_basic."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.construction import fmp_basic as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.construction.fmp_basic import (
        parse_full_name,
        get_prefix,
        get_factor_name,
        get_strategy_name,
        get_suffix,
        get_full_name,
        get_port_index,
        category_title,
    )

__all__ = [
    'parse_full_name',
    'get_prefix',
    'get_factor_name',
    'get_strategy_name',
    'get_suffix',
    'get_full_name',
    'get_port_index',
    'category_title',
]

sys.modules[__name__] = _implementation
