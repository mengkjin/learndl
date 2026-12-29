"""Compatibility alias for src.data.transform.min_chars.rolling, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform.min_chars import rolling as _implementation

if TYPE_CHECKING:
    from src.data.transform.min_chars.rolling import (
        MinCharsRollUpdater as MinCharsRollUpdater,
        QUANTILES as QUANTILES,
        ROLL_COLUMNS as ROLL_COLUMNS,
        ROLL_WINDOW as ROLL_WINDOW,
        TRAIL_SPECS as TRAIL_SPECS,
        calc_min_chars_roll as calc_min_chars_roll,
    )

__all__ = ['MinCharsRollUpdater', 'QUANTILES', 'ROLL_COLUMNS', 'ROLL_WINDOW', 'TRAIL_SPECS', 'calc_min_chars_roll']

sys.modules[__name__] = _implementation
