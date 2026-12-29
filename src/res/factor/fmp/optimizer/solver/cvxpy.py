"""Compatibility import for src.res.portfolio.optimizer.solver.cvxpy."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.solver import cvxpy as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.solver.cvxpy import (
        Solver,
    )

__all__ = [
    'Solver',
]

sys.modules[__name__] = _implementation
