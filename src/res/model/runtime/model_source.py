"""Compatibility alias for src.res.model.lifecycle.model_source."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.model_source import (
        parse_model_source as parse_model_source,
        model_source_path as model_source_path,
        validate_model_source_path as validate_model_source_path,
    )

from src.res.model.lifecycle import model_source as _implementation

__all__ = ['parse_model_source', 'model_source_path', 'validate_model_source_path']

sys.modules[__name__] = _implementation
