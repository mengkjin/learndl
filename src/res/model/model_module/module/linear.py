"""Compatibility alias for src.res.model.prediction.module.linear."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.module.linear import (
        LinearPredictor as LinearPredictor,
    )

from src.res.model.prediction.module import linear as _implementation

__all__ = ['LinearPredictor']

sys.modules[__name__] = _implementation
