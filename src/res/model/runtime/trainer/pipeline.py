"""Compatibility alias for src.res.model.training.pipeline."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.pipeline import (
        BasePipeline as BasePipeline,
        TrainerPipeline as TrainerPipeline,
    )

from src.res.model.training import pipeline as _implementation

__all__ = ['BasePipeline', 'TrainerPipeline']

sys.modules[__name__] = _implementation
