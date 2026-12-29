"""Compatibility import for src.res.portfolio.optimizer.solver.mosek."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.solver import mosek as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.solver.mosek import (
        Solver,
        INF,
        mosek_bnd_key,
        enum,
    )

__all__ = [
    'Solver',
    'INF',
    'mosek_bnd_key',
    'enum',
]

sys.modules[__name__] = _implementation
