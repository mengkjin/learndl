"""Compatibility alias for src.res.model.core.transform."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.core.transform import (
        batch_data_flatten_x as batch_data_flatten_x,
        batch_data_to_boost_input as batch_data_to_boost_input,
        batch_loader_concat as batch_loader_concat,
        batch_loader_to_boost_input as batch_loader_to_boost_input,
    )

from src.res.model.core import transform as _implementation

__all__ = ['batch_data_flatten_x', 'batch_data_to_boost_input', 'batch_loader_concat', 'batch_loader_to_boost_input']

sys.modules[__name__] = _implementation
