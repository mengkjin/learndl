"""Compatibility import for src.res.portfolio.optimizer.interpreter.solver_input."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.interpreter import solver_input as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.interpreter.solver_input import (
        SolverInput,
        Relaxer,
        SolveCond,
        SolveVars,
        rescale_array,
    )

__all__ = [
    'SolverInput',
    'Relaxer',
    'SolveCond',
    'SolveVars',
    'rescale_array',
]

sys.modules[__name__] = _implementation
