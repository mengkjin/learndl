"""Compatibility import for src.res.portfolio.analytics.plot.optim_pf."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.analytics.plot import optim_pf as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.analytics.plot.optim_pf import (
        Plotter,
        DROP_KEYS,
        MAJOR_KEYS,
    )

__all__ = [
    'Plotter',
    'DROP_KEYS',
    'MAJOR_KEYS',
]

sys.modules[__name__] = _implementation
