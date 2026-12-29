"""Compatibility alias for src.res.model.config.phases."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.phases import (
        PhaseOptions as PhaseOptions,
        uses_global2top as uses_global2top,
        validate_phase_plan as validate_phase_plan,
        limit_phase_budget as limit_phase_budget,
    )

from src.res.model.config import phases as _implementation

__all__ = ['PhaseOptions', 'uses_global2top', 'validate_phase_plan', 'limit_phase_budget']

sys.modules[__name__] = _implementation
