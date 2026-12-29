"""Compatibility alias for src.res.model.prediction.calculator."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.calculator import (
        ModelCalculator as ModelCalculator,
    )

from src.res.model.prediction import calculator as _implementation

__all__ = ['ModelCalculator']

sys.modules[__name__] = _implementation
