"""Compatibility import for src.res.portfolio.analytics.plot.top_pf."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.analytics.plot import top_pf as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.analytics.plot.top_pf import (
        Plotter,
        MAJOR_KEYS,
    )

__all__ = [
    'Plotter',
    'MAJOR_KEYS',
]

sys.modules[__name__] = _implementation
