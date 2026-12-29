"""Compatibility import for src.res.portfolio.optimizer.interpreter.optim_input."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.interpreter import optim_input as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.interpreter.optim_input import (
        OptimizedPortfolioInput,
    )

__all__ = [
    'OptimizedPortfolioInput',
]

sys.modules[__name__] = _implementation
