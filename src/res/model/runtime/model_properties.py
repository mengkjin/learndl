"""Compatibility alias for src.res.model.lifecycle.model_properties."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.model_properties import (
        write_properties as write_properties,
        coverage as coverage,
        Phase as Phase,
        track_phase as track_phase,
        has_completed_fit as has_completed_fit,
    )

from src.res.model.lifecycle import model_properties as _implementation

__all__ = ['write_properties', 'coverage', 'Phase', 'track_phase', 'has_completed_fit']

sys.modules[__name__] = _implementation
