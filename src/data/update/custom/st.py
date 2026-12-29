"""Compatibility alias for src.data.transform.st, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform import st as _implementation

if TYPE_CHECKING:
    from src.data.transform.st import (
        STHistory as STHistory,
        STUpdater as STUpdater,
    )

__all__ = ['STHistory', 'STUpdater']

sys.modules[__name__] = _implementation
