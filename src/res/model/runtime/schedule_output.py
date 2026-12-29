"""Compatibility alias for src.res.model.config.schedule_output."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.schedule_output import (
        saved_reference as saved_reference,
        linear_model_available as linear_model_available,
        validate_model_source as validate_model_source,
        guard_model_source as guard_model_source,
        save_model_source as save_model_source,
    )

from src.res.model.config import schedule_output as _implementation

__all__ = ['saved_reference', 'linear_model_available', 'validate_model_source', 'guard_model_source', 'save_model_source']

sys.modules[__name__] = _implementation
