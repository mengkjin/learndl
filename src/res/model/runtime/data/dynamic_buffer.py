"""Compatibility alias for src.res.model.data.dynamic_buffer."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.dynamic_buffer import (
        DynamicDataBuffer as DynamicDataBuffer,
        BufferStage as BufferStage,
    )

from src.res.model.data import dynamic_buffer as _implementation

__all__ = ['DynamicDataBuffer', 'BufferStage']

sys.modules[__name__] = _implementation
