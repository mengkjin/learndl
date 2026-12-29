"""Compatibility alias for src.res.model.prediction.module.null."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.module.null import (
        NullPredictor as NullPredictor,
    )

from src.res.model.prediction.module import null as _implementation

__all__ = ['NullPredictor']

sys.modules[__name__] = _implementation
