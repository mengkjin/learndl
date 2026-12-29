"""Compatibility import for src.res.portfolio.optimizer.optim."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer import optim as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.optim import (
        OptimizedPortfolioCreatorConfig,
        OptimizedPortfolioCreator,
    )

__all__ = [
    'OptimizedPortfolioCreatorConfig',
    'OptimizedPortfolioCreator',
]

sys.modules[__name__] = _implementation
