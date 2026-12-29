"""Compatibility alias for src.res.model.training.texts."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.texts import (
        TrainerTexts as TrainerTexts,
    )

from src.res.model.training import texts as _implementation

__all__ = ['TrainerTexts']

sys.modules[__name__] = _implementation
