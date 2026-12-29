"""Compatibility alias for src.data.transform.min_chars.daily, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform.min_chars import daily as _implementation

if TYPE_CHECKING:
    from src.data.transform.min_chars.daily import (
        APPROX_FEATURES as APPROX_FEATURES,
        COMPUTABLE_FEATURES as COMPUTABLE_FEATURES,
        DROPPED_FEATURES as DROPPED_FEATURES,
        MinCharsDailyUpdater as MinCharsDailyUpdater,
        OMITTED_OHLC as OMITTED_OHLC,
        OUTPUT_COLUMNS as OUTPUT_COLUMNS,
        REDEFINED_FEATURES as REDEFINED_FEATURES,
        calc_min_chars as calc_min_chars,
    )

__all__ = [
    'APPROX_FEATURES', 'COMPUTABLE_FEATURES', 'DROPPED_FEATURES', 'MinCharsDailyUpdater',
    'OMITTED_OHLC', 'OUTPUT_COLUMNS', 'REDEFINED_FEATURES', 'calc_min_chars',
]

sys.modules[__name__] = _implementation
