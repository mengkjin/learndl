"""Storage columns and projections for financial Feather partitions."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import polars as pl

__all__ = [
    'DOWNLOADED_AT', 'OBSERVED_UNTIL', 'AVAILABLE_FROM', 'REPLACED_FROM', 'LEGACY_ROW',
    'VERSION_COLUMNS', 'version_columns', 'observed_rows', 'legacy_rows', 'legacy_rows_pl',
]

DOWNLOADED_AT = 'downloaded_at'
OBSERVED_UNTIL = '_vendor_observed_until'
AVAILABLE_FROM = '_vendor_available_from'
REPLACED_FROM = '_vendor_replaced_from'
LEGACY_ROW = '_vendor_legacy_row'
VERSION_COLUMNS = (DOWNLOADED_AT, OBSERVED_UNTIL, AVAILABLE_FROM, REPLACED_FROM, LEGACY_ROW)


def version_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """Add the initial version metadata with unknown acquisition times."""
    present = set(VERSION_COLUMNS).intersection(rows.columns)
    if present == set(VERSION_COLUMNS):
        return rows
    if present:
        raise ValueError(f'Incomplete financial version metadata: {sorted(present)}')
    return rows.assign(**{
        DOWNLOADED_AT: pd.Series(pd.NaT, index=rows.index, dtype='datetime64[ns, UTC]'),
        OBSERVED_UNTIL: pd.Series(pd.NaT, index=rows.index, dtype='datetime64[ns, UTC]'),
        AVAILABLE_FROM: pd.Series(pd.NA, index=rows.index, dtype='Int64'),
        REPLACED_FROM: pd.Series(pd.NA, index=rows.index, dtype='Int64'),
        LEGACY_ROW: True,
    })


def observed_rows(rows: pd.DataFrame, *, include_archive_marker: bool = False) -> pd.DataFrame:
    """Return exactly the last complete vendor snapshot, including duplicate rows."""
    if DOWNLOADED_AT in rows:
        rows = rows.loc[rows[OBSERVED_UNTIL].isna()].drop(columns=list(VERSION_COLUMNS)).reset_index(drop=True)
    if not include_archive_marker and '_retained_disclosure' in rows:
        rows = rows.drop(columns='_retained_disclosure')
    return rows


def legacy_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Expose the legacy statement inputs and retain unconfirmed withdrawals."""
    if DOWNLOADED_AT not in rows:
        return rows
    mask = ~rows[LEGACY_ROW].eq(False) & rows[REPLACED_FROM].isna()
    return rows.loc[mask].drop(columns=list(VERSION_COLUMNS))


def legacy_rows_pl(rows: pl.DataFrame) -> pl.DataFrame:
    """Read the same compatibility view using Polars."""
    if DOWNLOADED_AT not in rows.columns:
        return rows
    import polars as pl

    return rows.filter(pl.col(LEGACY_ROW).fill_null(True) & pl.col(REPLACED_FROM).is_null()).drop(list(VERSION_COLUMNS))
