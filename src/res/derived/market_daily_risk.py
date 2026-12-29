"""
Market-level aggregation of daily microstructure risk features.

Aggregates the same 8 risk features from ``daily_risk.py`` across all stocks
using feature-specific cap/amount weights and aggregate ratios, producing a market-level
time series stored as a single table in ``market_daily/risk``.

Unlike ``DailyRiskUpdater``, results are appended to one database file rather
than stored per date, using ``append_result`` to merge and deduplicate.
"""

from __future__ import annotations
import pandas as pd

from src.proj import CALENDAR, DB, Load, Base, Dates
from src.proj.db.io.output_lock import output_lock
from src.data.update.basic import BasicCustomUpdater
from src.res.risk.market_daily import (
    market_risk_inputs as _get_inputs,
    calc_market_daily_risk,
    market_day_true_range,
    market_day_turnover,
    market_day_largebuy_price_deviation,
    market_day_smallbuy_percentage,
    market_day_sqrt_avg_size,
    market_day_open_close_percentage,
    market_day_5min_ret_volatility,
    market_day_5min_ret_skewness,
    MINUTE_VERSION,
    MINUTE_METRICS,
    pandas_market_returns,
    polars_minutes,
)

__all__ = [
    'MarketDailyRiskUpdater', 'calc_market_daily_risk', 'market_day_true_range', 'market_day_turnover',
    'market_day_largebuy_price_deviation', 'market_day_smallbuy_percentage', 'market_day_sqrt_avg_size',
    'market_day_open_close_percentage', 'market_day_5min_ret_volatility',
    'market_day_5min_ret_skewness', 'MINUTE_VERSION', 'MINUTE_METRICS', 'pandas_market_returns',
    'polars_minutes',
]


class MarketDailyRiskUpdater(BasicCustomUpdater):
    """Registered updater for market-level daily risk features."""
    UPDATE_ORDER = 4

    START_DATE = 20100101
    SOURCE_DATE_FLOOR = ('trade', '5min')
    DB_SRC = "market_daily"
    DB_KEY = "risk"

    @classmethod
    def calculate(cls, date: int, *, backend: str = "polars", inputs=None):
        """Compute one date; Polars independently replaces four minute-derived metrics."""
        return calc_market_daily_risk(date, inputs=_get_inputs(date) if inputs is None else inputs, backend=backend)

    @classmethod
    def proceed_update(
        cls,
        start: int | None = None,
        end: int | None = None,
        overwrite: bool = False,
        **kwargs,
    ) -> Base.UpdateFlag:
        """Update market-level risk features for all missing dates and append to the data."""
        start = max(start or cls.START_DATE, cls.START_DATE)
        end = end or min(
            CALENDAR.updated(), DB.max_date("trade", "5min", use_alt=True)
        )
        if overwrite:
            stored_dates = Dates()
        else:
            stored_df = Load.df(DB.path(cls.DB_SRC, cls.DB_KEY))
            stored_dates = (
                Dates()
                if stored_df.empty
                else Dates(stored_df.reset_index()["date"].to_numpy(int))
            )
        target_dates = Dates(start, end).diff(stored_dates)

        if target_dates.empty:
            return Base.UpdateFlag.SKIPPED

        new_dfs: list[pd.DataFrame] = []
        for date in target_dates:
            new_dfs.append(cls.calculate(date))
            cls.logger.stdout(f"Calculate market daily risk at {date}", idt=2, vb=2)

        cls.append_result(pd.concat(new_dfs))
        return Base.UpdateFlag.SUCCESS

    @classmethod
    def update_one(cls, date: int):
        """Compute and append market risk features for a single ``date``."""
        cls.append_result(cls.calculate(date))

    @classmethod
    def append_result(cls, new_df: pd.DataFrame, *, save=None):
        """
        Merge ``new_df`` with the existing database table, deduplicate by date, and overwrite.

        Keeps the ``last`` value when duplicate dates exist (allows reprocessing).
        """
        with output_lock(DB.path(cls.DB_SRC, cls.DB_KEY)):
            previous = DB.load(cls.DB_SRC, cls.DB_KEY)
            combined = pd.concat([previous, new_df])
            if combined.empty:
                return
            combined = combined.drop_duplicates('date', keep='last').sort_values('date').reset_index(drop=True)
            if save is None:
                DB.save(combined, cls.DB_SRC, cls.DB_KEY, indent=cls.logger.indent + 1,
                        vb_level=cls.logger.vb_level + 1)
            else:
                save(combined, cls.DB_SRC, cls.DB_KEY)
