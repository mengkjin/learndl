"""Convert DataBlock frames and fill their time and feature axes in place."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
import pandas as pd
import polars as pl
import torch

from src.proj import Logger
from src.shared.numeric.basic import forward_fillna

if TYPE_CHECKING:
    from .data_block import DataBlock

__all__ = ['AutoFillOption', 'autofill_values', 'forward_fill_time', 'from_pandas', 'from_polars',
           'to_dataframe', 'trace_block', 'PRICE_FEATURES', 'VOLUME_FEATURES']

AutoFillOption: TypeAlias = Literal['forward'] | int | float

INDAY_MARK_COLUMNS: tuple[str, ...] = ('inday', 'minute')
VOLUME_FEATURES = ('volume', 'amount', 'turn_tt', 'turn_fl', 'turn_fr')
PRICE_FEATURES = ('preclose', 'close', 'high', 'low', 'open', 'vwap')


def trace_block(tag: str, **objects) -> None:
    if os.environ.get('LEARNDL_MEMORY_TRACE') == '1':
        from src.data.util.mem_trace import trace_stage
        trace_stage(tag, **objects)


def from_polars(cls: type[DataBlock], df : pl.DataFrame | None) -> DataBlock:
    """convert polars dataframe to DataBlock"""
    if df is None or df.is_empty():
        return cls()

    trace_block(f'from-polars input rows={df.height}', df=df)

    # 1. Define the unique keys (keep these eager for the shape)
    assert 'secid' in df.columns and 'date' in df.columns , f'{df.columns} must contain secid and date'
    inday_marks = [inday_mark for inday_mark in INDAY_MARK_COLUMNS if inday_mark in df.columns]
    assert len(inday_marks) <= 1 , f'{df.columns} must contain less than one of {INDAY_MARK_COLUMNS}'
    secid = df['secid'].unique().sort()
    date  = df['date'].unique().sort()
    if inday_marks:
        if inday_marks[0] != 'inday':
            df = df.with_columns(pl.col(inday_marks[0]).cast(pl.Int64).alias('inday'))
        inday = df['inday'].unique().sort()
    else:
        df = df.with_columns(pl.lit(0).alias('inday'))
        inday = pl.Series('inday', [0])
    feature = [c for c in df.columns if c not in ['secid','date','inday']]

    # 2. Use the Lazy API for the heavy lifting
    # This creates a "Plan" that Polars will optimize before running
    grid_lazy = secid.to_frame().join(date.to_frame(), how="cross").join(inday.to_frame(), how="cross").lazy()
    trace_block(f'from-polars before-join N={secid.len()} T={date.len()} I={inday.len()} F={len(feature)}', df=df)
    values = (
        grid_lazy
        .join(df.lazy(), on=['secid', 'date' , 'inday'], how="left")
        .sort(['secid', 'date' , 'inday'])
        .select(feature)
        .collect()
    )
    trace_block('from-polars joined', dense=values)
    # Listing masks and other tensor transforms mutate the dense values in place.
    values = values.to_numpy(writable=True)
    trace_block('from-polars numpy', array=values)
    values = torch.from_numpy(values)
    try:
        values = values.reshape(secid.len(), date.len(), inday.len(), len(feature))
    except RuntimeError as exc:
        # Only pay for duplicate checks when the dense grid cannot be reshaped.
        keys = ['secid', 'date', 'inday']
        duplicates = df.filter(df.select(keys).is_duplicated())
        if duplicates.is_empty():
            raise
        duplicate_dates = duplicates['date'].unique().sort().to_list()
        Logger.warning(f'DataBlock.from_polars: duplicate stock/date/inday rows; '
                       f'dates: {duplicate_dates}. Removing identical rows before retrying.')
        unique = df.unique(maintain_order=True)
        conflicts = unique.filter(unique.select(keys).is_duplicated())
        if not conflicts.is_empty():
            conflict_dates = conflicts['date'].unique().sort().to_list()
            examples = conflicts.select(keys).unique().sort(keys).head(5).to_dicts()
            raise ValueError(f'DataBlock.from_polars: conflicting values for the same stock/date/inday; '
                             f'dates: {conflict_dates}; examples: {examples}') from exc
        del values
        values = torch.from_numpy(
            grid_lazy.join(unique.lazy(), on=keys, how='left').sort(keys)
            .select(feature).collect().to_numpy(writable=True)
        ).reshape(secid.len(), date.len(), inday.len(), len(feature))
    trace_block('from-polars tensor', tensor=values)
    block = cls(values , secid.to_numpy() , date.to_numpy() , feature)
    return block


def from_pandas(cls: type[DataBlock], df : pd.DataFrame | None) -> DataBlock:
    """convert pandas dataframe to DataBlock"""
    if df is None or df.empty:
        return cls()
    try:
        import xarray as xr
        from src.data.containers.nd import NdData
        coordinates = ['secid', 'date', *INDAY_MARK_COLUMNS]
        levels = [key for key in coordinates if key in df.index.names]
        if levels:
            df = df.reset_index(level=levels)
        df = df.set_index(['secid', 'date'])
        inday_marks = [inday_mark for inday_mark in INDAY_MARK_COLUMNS if inday_mark in df.columns]
        assert len(inday_marks) <= 1 , f'{df.columns} must contain less than one of {INDAY_MARK_COLUMNS}'
        if inday_marks:
            df = df.rename(columns = {inday_marks[0]:'inday'}).set_index('inday' , append = True)
        xarr = NdData.from_xarray(xr.Dataset.from_dataframe(df))
    except Exception as e:
        Logger.error(f'Failed to convert DataFrame to NdData: {e}')
        Logger.print_exc(e)
        Logger.display(df[df.index.duplicated()] , title = 'Duplicate index in DataFrame')
        raise
    try:
        block = cls(xarr.values , xarr.index[0] , xarr.index[1] , xarr.index[-1])
    except Exception:
        import src
        setattr(src , 'xarr' , xarr)
        Logger.stdout(xarr)
        raise
    return block


def to_dataframe(
    block: DataBlock , drop_inday = True , start : int | None = None , end : int | None = None
) -> pd.DataFrame:
    """
    Convert the block to a long-format pandas DataFrame.

    Index is ``MultiIndex [secid, date]`` (or ``[secid, date, inday]`` when
    ``drop_inday=False`` and N_inday > 1).  Columns match ``block.feature``.
    Optionally restricts to dates in ``[start, end]``.
    """
    if start is not None or end is not None:
        date_slice = np.repeat(True,len(block.date))
        if start is not None:
            date_slice[block.date < start] = False
        if end   is not None:
            date_slice[block.date > end]   = False
        values = block.values[:,date_slice]
        date = block.date[date_slice]
    else:
        values = block.values
        date = block.date
    if drop_inday and values.shape[2] == 1:
        df_index = pd.MultiIndex.from_product([block.secid.tolist() , date.tolist()] , names = ['secid' , 'date'])
    else:
        df_index = pd.MultiIndex.from_product([block.secid.tolist() , date.tolist() , block.inday.tolist()] , names = ['secid' , 'date' , 'inday'])
    df = pd.DataFrame(values.flatten(end_dim=-2).cpu().numpy() , index = df_index , columns = block.feature)
    return df


def autofill_values(
    cls: type[DataBlock],
    values : Any ,
    feature : np.ndarray | list[str] | tuple[str , ...] ,
    vol_feat : AutoFillOption = 0 ,
    vol_price : AutoFillOption = 'forward' ,
    vol_other : AutoFillOption = 'forward' ,
    * ,
    stretch : bool = True ,
) -> Any:
    """
    In-place feature-aware autofill on a values tensor/array.

    Same grouping rules as ``autofill``; does not require a ``DataBlock``
    instance so callers can fill clones without mutating cached blocks.
    """
    feat = np.asarray(feature)
    is_vol = np.isin(feat , VOLUME_FEATURES)
    is_price = np.isin(feat , PRICE_FEATURES)
    is_other = ~(is_vol | is_price)
    groups = (
        (is_vol , vol_feat) ,
        (is_price , vol_price) ,
        (is_other , vol_other) ,
    )
    active = [(mask , strategy) for mask , strategy in groups if mask.any()]
    if not active:
        return values
    first = active[0][1]
    if len(active) == 1 or all(strategy == first for _ , strategy in active[1:]):
        cls._apply_autofill(values , first , stretch = stretch)
        return values
    for mask , strategy in active:
        idx = np.where(mask)[0]
        sub = values[..., idx]
        cls._apply_autofill(sub , strategy , stretch = stretch)
        values[..., idx] = sub
    return values


def forward_fill_time(
    values : Any , * , force_value : Any = None , stretch : bool = True ,
) -> None:
    """
    In-place LOCF (or ``force_value`` span fill) along chronological time.

    ``values`` must be 4-D ``(N_secid, N_date, N_inday, N_feature)``.

    - ``stretch=False`` or ``N_inday == 1``: ``forward_fillna`` on date axis
      (axis=1) independently per inday slot.
    - ``stretch=True`` and ``N_inday > 1``: reshape to ``(N, T*I, F)``, fill
      along axis=1, restore ``(N, T, I, F)`` so carry propagates across
      intraday bars in true time order.
    """
    if values.ndim != 4:
        raise ValueError(f'Expected 4-D values (N,T,I,F), got shape={tuple(values.shape)}')
    n_secid , n_date , n_inday , n_feat = values.shape
    if (not stretch) or n_inday == 1:
        forward_fillna(values , axis = 1 , force_value = force_value , inplace = True)
        return
    # shape: (N, T, I, F) -> (N, T*I, F) chronological stretch
    flat = values.reshape(n_secid , n_date * n_inday , n_feat)
    filled = forward_fillna(flat , axis = 1 , force_value = force_value , inplace = True)
    # Write back when reshape/fill did not alias the original storage
    # (e.g. non-contiguous feature slice that forced a copy).
    if isinstance(values , torch.Tensor):
        if filled.data_ptr() != values.data_ptr():
            values.copy_(filled.reshape(n_secid , n_date , n_inday , n_feat))
    else:
        restored = np.asarray(filled).reshape(n_secid , n_date , n_inday , n_feat)
        if not np.shares_memory(restored , values):
            values[:] = restored
