"""Compatibility alias for src.data.transform.adjprice, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform import adjprice as _implementation

if TYPE_CHECKING:
    from src.data.transform.adjprice import (
        AdjPriceUpdater as AdjPriceUpdater,
    )

__all__ = ['AdjPriceUpdater']

sys.modules[__name__] = _implementation
