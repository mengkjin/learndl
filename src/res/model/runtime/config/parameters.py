"""Compatibility alias for src.res.model.config.parameters."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.parameters import (
        ConfigSourceOption as ConfigSourceOption,
        apply_model_overrides as apply_model_overrides,
        load_model_params as load_model_params,
        select_model_params as select_model_params,
    )

from src.res.model.config import parameters as _implementation

__all__ = ['ConfigSourceOption', 'apply_model_overrides', 'load_model_params', 'select_model_params']

sys.modules[__name__] = _implementation
