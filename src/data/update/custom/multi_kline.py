"""Compatibility alias for src.data.transform.multi_kline, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform import multi_kline as _implementation

if TYPE_CHECKING:
    from src.data.transform.multi_kline import (
        MultiKlineUpdater as MultiKlineUpdater,
        nday_kline as nday_kline,
    )

__all__ = ['MultiKlineUpdater', 'nday_kline']

sys.modules[__name__] = _implementation
