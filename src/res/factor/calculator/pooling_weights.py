"""Read, maintain and publish the weights used by weighted factor combinations."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.proj import DB
from src.proj.db.io.output_lock import output_lock

from .validation import validate_pooling_weights

if TYPE_CHECKING:
    from .factor_calc import WeightedPoolingCalculator

__all__ = ['drop_weights', 'load_weights', 'purge_weights', 'update_weights']


def load_weights(factor: WeightedPoolingCalculator) -> pd.DataFrame:
    """load pooling weight of a given date"""
    df = DB.load('pooling_weight' , factor.db_key , vb_level = 'never')
    return df


def drop_weights(factor: WeightedPoolingCalculator , after : int | None = None , overwrite = False):
    """trim pooling weight of a given date range"""
    if not overwrite:
        return
    if after is not None:
        factor.logger.alert1(f'Dropping pooling weight of {factor.factor_name} after {after}!', idt = 1)
        df = factor.load_pooling_weight().query('date < @after').reset_index(drop=True)
        DB.save(df , 'pooling_weight' , factor.db_key , indent = factor.indent , vb_level = factor.vb_level)
    else:
        factor.purge_pooling_weight(confirm = True)


def purge_weights(factor: WeightedPoolingCalculator , confirm : bool = False) -> None:
    """purge pooling weight of a given date"""
    if confirm:
        factor.logger.alert1(f'Purging pooling weight of {factor.factor_name}!')
        DB.path('pooling_weight' , factor.db_key).unlink(missing_ok = True)


def update_weights(
    factor: WeightedPoolingCalculator, date: int | None = None, overwrite: bool = False, *, start: int | None = None,
) -> None:
    """Publish calculated weights while retaining stored rows outside the target range."""
    target_dates = factor.update_calendar.slice(start=start, end=date)
    if not len(target_dates):
        return
    old_weights = factor.load_pooling_weight()
    if not overwrite and not old_weights.empty:
        target_dates = np.setdiff1d(target_dates, old_weights['date'])
    if not len(target_dates):
        return

    new_weight = factor.calc_pooling_weight(dates=target_dates, overwrite=overwrite)
    if 'date' not in new_weight.columns:
        new_weight = new_weight.reset_index(drop=False)
    with output_lock(DB.path('pooling_weight', factor.db_key)):
        old_weights = factor.load_pooling_weight()
        required = set(getattr(factor, 'sub_factors', ())) or (set(old_weights.columns) - {'date'})
        validate_pooling_weights(new_weight, map(int, target_dates), required,
                                 f'replacement weights for {factor.factor_name}')
        if not old_weights.empty:
            if overwrite:
                extra_columns = sorted(set(old_weights.columns) - set(new_weight.columns))
                if extra_columns:
                    metadata = old_weights[['date', *extra_columns]].drop_duplicates('date', keep='last')
                    new_weight = new_weight.merge(metadata, on='date', how='left')
                old_weights = old_weights.loc[~old_weights['date'].isin(target_dates)]
            else:
                new_weight = new_weight.loc[~new_weight['date'].isin(old_weights['date'])]
        if not new_weight.empty:
            weights = pd.concat([old_weights, new_weight], ignore_index=True).drop_duplicates(
                'date', keep='last'
            ).sort_values('date', ignore_index=True)
            if not DB.save(weights, 'pooling_weight', factor.db_key, indent=factor.indent, vb_level=factor.vb_level):
                raise OSError(f'Could not publish pooling weights for {factor.factor_name}')
    try:
        del factor.loaded_weight
    except AttributeError:
        pass
