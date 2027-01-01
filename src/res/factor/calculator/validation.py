"""Validate the keys and date coverage of factor publications."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

__all__ = ['validate_cross_section', 'validate_listed_cross_section', 'validate_factor_dates', 'validate_pooling_weights']


def validate_cross_section(frame: pd.DataFrame, factor: str, date: int) -> None:
    """Require one row per security in a nonempty dated factor output."""
    if (frame.empty or 'secid' not in frame or factor not in frame
            or frame['secid'].isna().any() or not frame['secid'].is_unique):
        raise ValueError(f'Incomplete cross-section for {factor} at {date}')
    if 'date' in frame and not frame['date'].eq(date).all():
        raise ValueError(f'Unexpected cross-section dates for {factor} at {date}')


def validate_listed_cross_section(frame: pd.DataFrame, factor: str, date: int) -> None:
    """Require exact membership even when individual factor values are missing."""
    from src.data.util.stock_info import INFO

    validate_cross_section(frame, factor, date)
    expected = INFO.publication_members(date)
    actual = set(frame['secid'])
    if expected != actual:
        missing, extra = expected - actual, actual - expected
        raise ValueError(f'Listing mismatch for {factor} at {date}: missing={len(missing)} {sorted(missing)[:8]}, '
                         f'extra={len(extra)} {sorted(extra)[:8]}')


def validate_factor_dates(
    frame: pd.DataFrame, dates: Iterable[int], label: str, *, exact: bool = True, allow_missing: bool = False,
) -> None:
    """Require each planned date once and optionally reject dates outside the plan."""
    expected = set(dates)
    if 'date' not in frame:
        raise ValueError(f'{label} has no date column')
    actual = frame['date'] if exact else frame.loc[frame['date'].isin(expected), 'date']
    missing = expected.difference(actual)
    if missing and not allow_missing:
        raise ValueError(f'{label} missing dates: {sorted(missing)}')
    if actual.isna().any() or not actual.is_unique or not expected.issuperset(actual):
        raise ValueError(f'{label} has duplicate or out-of-scope dates')


def validate_pooling_weights(frame: pd.DataFrame, dates: Iterable[int], columns: Iterable[str], label: str) -> None:
    """Require one complete, finite weight vector per planned date."""
    validate_factor_dates(frame, dates, f'Incomplete {label}')
    required = sorted(set(columns))
    if not set(required).issubset(frame.columns):
        raise ValueError(f'Incomplete {label}: missing weight columns')
    if not np.isfinite(frame.loc[:, required].to_numpy(dtype=float)).all():
        raise ValueError(f'Nonfinite {label}')
