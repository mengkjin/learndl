"""Compatibility alias for src.res.model.lifecycle.resume_validation."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.resume_validation import (
        resume_weight_paths as resume_weight_paths,
        validate_resume as validate_resume,
    )

from src.res.model.lifecycle import resume_validation as _implementation

__all__ = ['resume_weight_paths', 'validate_resume']

sys.modules[__name__] = _implementation
