"""Compatibility alias for src.res.model.evaluation.fmp_builder."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.fmp_builder import (
        ModelPortfolioBuilder as ModelPortfolioBuilder,
    )

from src.res.model.evaluation import fmp_builder as _implementation

__all__ = ['ModelPortfolioBuilder']

sys.modules[__name__] = _implementation
