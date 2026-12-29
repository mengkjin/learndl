"""Compatibility alias for src.res.model.training.base_trainer."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.base_trainer import (
        BaseTrainer as BaseTrainer,
        NewAttemptType as NewAttemptType,
        TrainerHookWrapper as TrainerHookWrapper,
    )

from src.res.model.training import base_trainer as _implementation

__all__ = ['BaseTrainer', 'NewAttemptType', 'TrainerHookWrapper']

sys.modules[__name__] = _implementation
