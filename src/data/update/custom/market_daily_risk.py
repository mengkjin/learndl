"""Compatibility alias for src.res.derived.market_daily_risk, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import market_daily_risk as _implementation

if TYPE_CHECKING:
    from src.res.derived.market_daily_risk import (
        MINUTE_METRICS as MINUTE_METRICS,
        MINUTE_VERSION as MINUTE_VERSION,
        MarketDailyRiskUpdater as MarketDailyRiskUpdater,
        calc_market_daily_risk as calc_market_daily_risk,
        market_day_5min_ret_skewness as market_day_5min_ret_skewness,
        market_day_5min_ret_volatility as market_day_5min_ret_volatility,
        market_day_largebuy_price_deviation as market_day_largebuy_price_deviation,
        market_day_open_close_percentage as market_day_open_close_percentage,
        market_day_smallbuy_percentage as market_day_smallbuy_percentage,
        market_day_sqrt_avg_size as market_day_sqrt_avg_size,
        market_day_true_range as market_day_true_range,
        market_day_turnover as market_day_turnover,
        pandas_market_returns as pandas_market_returns,
        polars_minutes as polars_minutes,
    )

__all__ = [
    'MINUTE_METRICS', 'MINUTE_VERSION', 'MarketDailyRiskUpdater', 'calc_market_daily_risk',
    'market_day_5min_ret_skewness', 'market_day_5min_ret_volatility',
    'market_day_largebuy_price_deviation', 'market_day_open_close_percentage',
    'market_day_smallbuy_percentage', 'market_day_sqrt_avg_size', 'market_day_true_range',
    'market_day_turnover', 'pandas_market_returns', 'polars_minutes',
]

sys.modules[__name__] = _implementation
