"""Compatibility alias for src.res.model.data.data_callback."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.data_callback import (
        DataCallbacks as DataCallbacks,
    )

from src.res.model.data import data_callback as _implementation

__all__ = ['DataCallbacks']

sys.modules[__name__] = _implementation
