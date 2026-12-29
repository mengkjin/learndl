"""Compatibility alias for src.res.model.training.pred_recorder."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.pred_recorder import (
        PredRecorder as PredRecorder,
    )

from src.res.model.training import pred_recorder as _implementation

__all__ = ['PredRecorder']

sys.modules[__name__] = _implementation
