"""Compatibility alias for src.res.model.prediction.predictor_model."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.predictor_model import (
        PredictorModel as PredictorModel,
    )

from src.res.model.prediction import predictor_model as _implementation

__all__ = ['PredictorModel']

sys.modules[__name__] = _implementation
