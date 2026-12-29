"""Compatibility alias for src.res.model.prediction.module.module_selector."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.module.module_selector import (
        get_predictor_module as get_predictor_module,
    )

from src.res.model.prediction.module import module_selector as _implementation

__all__ = ['get_predictor_module']

sys.modules[__name__] = _implementation
