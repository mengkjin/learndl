"""Compatibility alias for src.res.model.prediction.predictor."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.predictor import (
        ArchivedPredictorModel as ArchivedPredictorModel,
        ModelNumInputType as ModelNumInputType,
    )

from src.res.model.prediction import predictor as _implementation

__all__ = ['ArchivedPredictorModel', 'ModelNumInputType']

sys.modules[__name__] = _implementation
