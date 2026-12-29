"""Compatibility alias for src.res.model.prediction.module.nn_boost."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.module.nn_boost import (
        NNBoost as NNBoost,
    )

from src.res.model.prediction.module import nn_boost as _implementation

__all__ = ['NNBoost']

sys.modules[__name__] = _implementation
