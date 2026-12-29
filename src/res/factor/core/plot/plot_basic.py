"""Compatibility import for src.res.portfolio.analytics.plot.plot_basic."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.analytics.plot import plot_basic as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.analytics.plot.plot_basic import (
        PlotDfFigIterator,
        PlotMultipleData,
        PlotFactorData,
    )

__all__ = [
    'PlotDfFigIterator',
    'PlotMultipleData',
    'PlotFactorData',
]

sys.modules[__name__] = _implementation
