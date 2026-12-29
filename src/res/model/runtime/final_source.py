"""Compatibility alias for src.res.model.prediction.final_source."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.final_source import (
        final_weights as final_weights,
        prepare_final_values as prepare_final_values,
        FinalSource as FinalSource,
        FinalInputLoader as FinalInputLoader,
    )

from src.res.model.prediction import final_source as _implementation

__all__ = ['final_weights', 'prepare_final_values', 'FinalSource', 'FinalInputLoader']

sys.modules[__name__] = _implementation
