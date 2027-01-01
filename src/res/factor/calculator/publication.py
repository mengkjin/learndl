"""Validate and publish dated, market-history and periodic factor outputs."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.proj import Base, DB, Dates
from src.proj.db.io.output_lock import output_lock
from src.shared.numeric.return_version import RETURN_VERSION, check_stats_history, require_current_returns

from .validation import validate_cross_section, validate_factor_dates, validate_listed_cross_section

if TYPE_CHECKING:
    from .factor_calc import FactorCalculator, MarketFactorCalculator

__all__ = ['merge_stats', 'publish_cross_section', 'publish_market_history', 'publish_stats', 'replace_market_dates']


def merge_stats(old: pd.DataFrame, new: pd.DataFrame, source: str) -> pd.DataFrame:
    """Label only recalculated dates. Preserve the original marker or null on retained rows."""
    from src.shared.numeric.factor_groups import GROUPING_VERSION

    if len(old):
        check_stats_history(old, source)
    if 'return_version' in new:
        require_current_returns(new, source)
    current = new.assign(grouping_version=GROUPING_VERSION, return_version=RETURN_VERSION)
    return (pd.concat([old, current], ignore_index=True).drop_duplicates('date', keep='last')
            .sort_values('date', ignore_index=True))


def publish_stats(
    factor: FactorCalculator , stats_type : Base.lit.FactorStatsPeriod , dates : Base.alias.DateType ,
    overwrite = False, *, save=None, log_success=True, require_complete=False
) -> Dates:
    """Publish daily or weekly stats and return the dates actually written."""
    if dates is None:
        dates = factor.stats_target_dates()[stats_type]
    else:
        dates = Dates(dates)
        if not overwrite:
            dates = dates.intersect(factor.stats_target_dates()[stats_type])
    if dates.empty:
        return Dates()

    new_df = getattr(factor.Factor(dates) , f'{stats_type}_stats')()
    if new_df.empty and not require_complete:
        return Dates()
    validate_factor_dates(new_df, dates, f'{factor.factor_name} {stats_type} stats',
                          allow_missing=not require_complete)
    with output_lock(DB.path(f'factor_stats_{stats_type}', factor.db_key)):
        old_df = DB.load(f'factor_stats_{stats_type}', factor.db_key, vb_level='never')
        df = merge_stats(old_df, new_df, f'{factor.db_key}/{stats_type}')
        if save is None:
            if not DB.save(df, f'factor_stats_{stats_type}', factor.db_key,
                           indent=factor.indent + 1, vb_level=factor.vb_level):
                raise OSError(f'Could not publish {stats_type} stats for {factor.factor_name}')
        else:
            save(df, f'factor_stats_{stats_type}', factor.db_key)
    written = Dates(new_df['date'])
    if log_success:
        factor.logger.stdout(f'Updated {stats_type} stats of {factor.factor_name} at {written}', idt=1)
    return written


def publish_cross_section(factor: FactorCalculator , date : int , strict_validation = True , overwrite = False,
                          *, lock_path: Callable[[int], Path]) -> bool:
    """store factor data after calculate"""
    if not overwrite and DB.path(factor.db_src , factor.db_key , date).exists():
        return False

    df = factor(date)
    validate_cross_section(df, factor.factor_name, date)
    df = factor.validate_value(df , date , strict = strict_validation)

    with output_lock(lock_path(date)):
        if not overwrite and lock_path(date).exists():
            return False
        validate_listed_cross_section(df, factor.factor_name, date)
        factor._df = df
        factor._date = date
        return DB.save(df , factor.db_src , factor.db_key , date , indent = factor.indent + 1 , vb_level = 'max')


def publish_market_history(factor: MarketFactorCalculator, date: int, vb_level: Base.lit.VerbosityLevel) -> bool:
    df = factor.calc_history(date)
    validate_factor_dates(df, (date,), factor.factor_name, exact=False)
    validate_factor_dates(df, df['date'], factor.factor_name)
    df = factor.validate_value(df, date, strict=True)
    return DB.save(df, factor.db_src, factor.db_key, vb_level=vb_level)


def replace_market_dates(factor: MarketFactorCalculator, date: int, strict_validation=True, overwrite=False) -> bool:
    """Validate the new rows and serialize replacement of the shared history."""
    path = DB.path(factor.db_src, factor.db_key)
    with output_lock(path):
        if not path.exists():
            return factor._publish_history(date, factor.vb_level)
        old_df = DB.load(factor.db_src, factor.db_key, vb_level='never')
        if not overwrite and not old_df.empty and old_df['date'].eq(date).any():
            return False
        df = factor(date)
        validate_factor_dates(df, (date,), factor.db_key, exact=False)
        validate_factor_dates(df, df['date'], factor.db_key)
        df = factor.validate_value(df, date, strict=strict_validation)
        combined = pd.concat([old_df, df], ignore_index=True).drop_duplicates(
            'date', keep='last' if overwrite else 'first',
        )
        combined = combined.sort_values('date').reset_index(drop=True)
        return DB.save(combined, factor.db_src, factor.db_key, indent=factor.indent + 1, vb_level='max')
