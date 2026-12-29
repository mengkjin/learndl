"""Compatibility alias for src.res.derived.daily_risk, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import daily_risk as _implementation

if TYPE_CHECKING:
    from src.res.derived.daily_risk import (
        DailyRiskUpdater as DailyRiskUpdater,
        calc_daily_risk as calc_daily_risk,
        day_largebuy_price_deviation as day_largebuy_price_deviation,
        day_smallbuy_percentage as day_smallbuy_percentage,
        day_true_range as day_true_range,
        day_turnover as day_turnover,
    )

__all__ = [
    'DailyRiskUpdater', 'calc_daily_risk', 'day_largebuy_price_deviation', 'day_smallbuy_percentage',
    'day_true_range', 'day_turnover',
]

sys.modules[__name__] = _implementation
