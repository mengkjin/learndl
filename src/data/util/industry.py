"""Validate complete Tushare SW membership snapshots before publication and replay."""
from __future__ import annotations

import pandas as pd

from src.proj import MACHINE

__all__ = ['industry_labels', 'validate_industry_history']


def industry_labels(history: pd.DataFrame) -> pd.Series:
    """Use the same L2 mapping for checks and date queries."""
    labels = history['l2_name'].map(MACHINE.dfdata.get('mapping/industry/tushare')['indus'])
    if labels.isna().any():
        missing = history.loc[labels.isna(), 'l2_name'].unique()[:5]
        raise ValueError(f'Unmapped SW industry names {missing.tolist()}')
    return labels


def validate_industry_history(history: pd.DataFrame, *, previous: pd.DataFrame | None = None) -> None:
    """Reject conflicting memberships and missing intervals without inventing continuity.

    Dates are inclusive. A vendor correction may split, merge, reclassify or close
    an interval. A complete refresh losing a whole interval needs investigation.
    """
    keys = ['secid', 'in_date', 'out_date']
    required = {*keys, 'l2_name', 'is_new'}
    if history.empty or not required.issubset(history.columns):
        raise ValueError('Missing SW industry history or membership columns')
    if set(history.is_new) != {'Y', 'N'} or (history.is_new.eq('Y') != history.out_date.eq(99991231)).any():
        raise ValueError('Incomplete SW industry snapshot or inconsistent open intervals')
    if history[keys].isna().any().any() or (history.secid <= 0).any() or (history.in_date > history.out_date).any():
        raise ValueError('Invalid SW industry keys or intervals')
    for dates in (history.in_date, history.out_date[history.is_new.eq('N')]):
        if not dates.between(10000101, 99991231).all() or pd.to_datetime(dates, format='%Y%m%d', errors='coerce').isna().any():
            raise ValueError('Invalid SW industry date')

    intervals = history[keys].assign(indus=industry_labels(history)).drop_duplicates()
    pairs = intervals.merge(intervals, on='secid')
    conflicts = pairs.loc[
        (pairs.in_date_x <= pairs.in_date_y) & (pairs.in_date_y <= pairs.out_date_x)
        & (pairs.indus_x != pairs.indus_y), 'secid'
    ].unique()
    if len(conflicts):
        raise ValueError(f'Conflicting SW industry intervals for {len(conflicts)} securities, sample={conflicts[:5]}')

    if previous is None or previous.empty:
        return
    old = previous[keys].drop_duplicates().reset_index(drop=True)
    matches = old.reset_index().merge(intervals, on='secid')
    covered = matches.loc[
        (matches.in_date_x <= matches.out_date_y) & (matches.in_date_y <= matches.out_date_x), 'index'
    ]
    lost = old.loc[~old.index.isin(covered)]
    if not lost.empty:
        raise ValueError(f'SW industry lost {len(lost)} intervals, sample={lost.head().to_dict("records")}')
