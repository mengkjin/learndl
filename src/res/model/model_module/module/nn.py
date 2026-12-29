"""Compatibility alias for src.res.model.prediction.module.nn."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.module.nn import (
        NNPredictor as NNPredictor,
    )

from src.res.model.prediction.module import nn as _implementation

__all__ = ['NNPredictor']

sys.modules[__name__] = _implementation
