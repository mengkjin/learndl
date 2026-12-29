"""Compatibility alias for src.res.model.prediction.module.boost."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.module.boost import (
        BoostPredictor as BoostPredictor,
    )

from src.res.model.prediction.module import boost as _implementation

__all__ = ['BoostPredictor']

sys.modules[__name__] = _implementation
