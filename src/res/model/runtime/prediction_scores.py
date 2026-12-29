"""Compatibility alias for src.res.model.prediction.prediction_scores."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.prediction_scores import (
        evaluation_score_names as evaluation_score_names,
    )

from src.res.model.prediction import prediction_scores as _implementation

__all__ = ['evaluation_score_names']

sys.modules[__name__] = _implementation
