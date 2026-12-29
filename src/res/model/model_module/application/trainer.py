"""Compatibility alias for src.res.model.training.trainer."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.trainer import (
        ModelTrainer as ModelTrainer,
        ModelLogOperation as ModelLogOperation,
    )

from src.res.model.training import trainer as _implementation

__all__ = ['ModelTrainer', 'ModelLogOperation']

sys.modules[__name__] = _implementation
