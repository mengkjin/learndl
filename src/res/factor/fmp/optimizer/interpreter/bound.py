"""Compatibility import for src.res.portfolio.optimizer.interpreter.bound."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.interpreter import bound as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.interpreter.bound import (
        StockBound,
        StockPool,
        IndustryPool,
        GeneralBound,
        ValidRange,
        STOCK_UB,
        STOCK_LB,
        FloatOrArray,
        ArrayOrNone,
        GeneralBoundType,
    )

__all__ = [
    'StockBound',
    'StockPool',
    'IndustryPool',
    'GeneralBound',
    'ValidRange',
    'STOCK_UB',
    'STOCK_LB',
    'FloatOrArray',
    'ArrayOrNone',
    'GeneralBoundType',
]

sys.modules[__name__] = _implementation
