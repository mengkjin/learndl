"""Read stored factor data and statistics and remove superseded output."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.shared.numeric.return_version import require_current_returns
from src.proj import Base, DB, Dates, Load, Save

if TYPE_CHECKING:
    from .factor_calc import FactorCalculator, MarketFactorCalculator

__all__ = ['load_factor_rows', 'load_stats', 'market_history_dates', 'remove_dated_factor',
           'stats_dates', 'trim_market_history']


def load_factor_rows(factor: FactorCalculator , date : int | None = None , closest = False) -> pd.DataFrame:
    """load full factor value of a given date"""
    df = DB.load(factor.db_src , factor.db_key , date , closest = closest , vb_level = 'never')
    return df


def remove_dated_factor(factor_type: type[FactorCalculator] , date : int) -> bool:
    """clear stored data of factor"""
    path = factor_type.target_path(date)
    if not path.exists():
        return False
    else:
        path.unlink(missing_ok = True)
        return True


def stats_dates(factor_type: type[FactorCalculator]) -> dict[Base.lit.FactorStatsPeriod, Dates]:
    """return dates of factor stats"""
    stats_types: tuple[Base.lit.FactorStatsPeriod, ...] = ('daily', 'weekly')
    dates: dict[Base.lit.FactorStatsPeriod, Dates] = {}
    for stats_type in stats_types:
        df = load_stats(stats_type, factor_type.db_key)
        dates[stats_type] = Dates(None if df.empty else df['date'].to_numpy(int))
    return dates


def market_history_dates(factor_type: type[MarketFactorCalculator] , start : int | None = None , end : int | None = None , step : int = 1) -> Dates:
    """return stored dates of factor data"""
    df = DB.load(factor_type.db_src , factor_type.db_key , vb_level = 'never')
    dates = Dates(df['date'].to_numpy(int)) if not df.empty else Dates()
    return dates.slice(start , end , step)


def trim_market_history(factor_type: type[MarketFactorCalculator] , date : int) -> bool:
    """clear stored data of factor"""
    path = factor_type.target_path(date)
    if not path.exists():
        return False
    else:
        df = Load.df(path)
        if df.empty:
            return False
        df = df.loc[df['date'] <= date].reset_index(drop=True)
        Save.df(df , path , overwrite = True , prefix = f'MarketFactor')
        return True


def load_stats(period: Base.lit.FactorStatsPeriod, key: str) -> pd.DataFrame:
    """Read the published statistics for a factor and period."""
    frame = DB.load(f'factor_stats_{period}', key, vb_level='never')
    if len(frame):
        require_current_returns(frame, f'{key}/{period}')
    return frame
