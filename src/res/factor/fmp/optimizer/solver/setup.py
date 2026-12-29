"""Compatibility import for src.res.portfolio.optimizer.solver.setup."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.solver import setup as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.solver.setup import (
        setup_solvers,
        setup_mosek_lic,
    )

__all__ = [
    'setup_solvers',
    'setup_mosek_lic',
]

sys.modules[__name__] = _implementation
