"""Mapper and processor for dataframes."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import pandas as pd
from typing import Any   , TypeVar , TYPE_CHECKING
from collections.abc import Callable, Iterable

from src.proj.core import lit
from src.proj.log import Logger
from .code_mapper import secid2secid, secid2secid_polars

if TYPE_CHECKING:
    import polars as pl
    T = TypeVar('T' , bound = pd.DataFrame | pl.DataFrame)

__all__ = ['dfHandler', 'quiet_empty_stock_factors']

_empty_counts: ContextVar[dict[str, int] | None] = ContextVar('empty_factor_counts', default=None)


@contextmanager
def quiet_empty_stock_factors():
    """Aggregate only empty stock-factor diagnostics; errors and source warnings remain visible."""
    counts: dict[str, int] = {}
    token = _empty_counts.set(counts)
    try:
        yield counts
    finally:
        _empty_counts.reset(token)


# The local archive has sparse early filings and continuous quarterly files from 2005Q2.
_CASHFLOW_QUARTERLY_START = '20050630'


def _quiet_empty(syntax: str):
    period = syntax.removeprefix('financial.cashflow.')
    if period != syntax and len(period) == 8 and period.isdecimal() and period < _CASHFLOW_QUARTERLY_START:
        return True
    counts = _empty_counts.get()
    if counts is None or not syntax.startswith('stock_factor.'):
        return False
    key = '.'.join(syntax.split('.')[:2])
    counts[key] = counts.get(key, 0) + 1
    return True


class dfHandler:
    @classmethod
    def reset_index_pandas(cls , df : T , reset = True) -> T:
        """reset index which are not None"""
        if not isinstance(df , pd.DataFrame):
            return df
        if not reset or df is None or df.empty:
            return df
        old_index = [index for index in df.index.names if index]
        df = df.reset_index(old_index , drop = False)
        if df.index.__class__.__qualname__ == 'RangeIndex':
            df = df.reset_index(drop = True)
        return df

    @classmethod
    def default_mapper(cls , df : T) -> T:
        """reset index which default mapper not None"""
        ret : Any = df
        import polars as pl
        if isinstance(df , pd.DataFrame):
            if 'date' in df.index.names and 'date' in df.columns:
                df = df.reset_index('date' , drop = True)
            old_index = [idx for idx in df.index.names if idx]
            df = cls.reset_index_pandas(df)
            if 'secid' in df.columns:  
                df['secid'] = secid2secid(df['secid'])
            if old_index: 
                df = df.set_index(old_index)
            ret = df
        elif isinstance(df , pl.DataFrame):
            if 'secid' in df.columns: 
                ret = df.with_columns(secid2secid_polars(df['secid']).alias('secid'))
        else:
            raise ValueError(f'Unsupported dataframe type: {type(df)}')
        return ret

    @classmethod
    def load_process_pandas(
        cls , df : pd.DataFrame , date = None, * , reassign_date_col : str | None = None , check_na_cols = False , 
        syntax : str = 'some df' , reset_index = True , ignored_fields : list[str] | None = None , indent = 1 , vb_level : lit.VerbosityLevel = 'max'
    ) -> pd.DataFrame:
        """process dataframe , check empty / all-NA and try reset index"""
        if reassign_date_col and date is not None: 
            df[reassign_date_col] = date

        if df.empty:
            if not _quiet_empty(syntax):
                Logger.only_once(f'{syntax} is empty' , mark = f'{syntax} empty' , printer = 'alert1' , indent = indent , vb_level = vb_level)
        else:
            na_cols : pd.Series | Any = df.isna().all()
            if na_cols.all():
                Logger.only_once(f'{syntax} is all-NA' , mark = f'{syntax} all_na' , printer = 'alert1' , indent = indent , vb_level = vb_level)
            elif check_na_cols and na_cols.any():
                Logger.only_once(f'{syntax} has columns [{str(df.columns[na_cols])}] all-NA' , mark = f'{syntax} all_cols_na' , 
                                 printer = 'alert1' , indent = indent , vb_level = vb_level)

        df = cls.reset_index_pandas(df , reset_index)
        if ignored_fields: 
            df = df.drop(columns=ignored_fields , errors='ignore')
        return df

    @classmethod
    def load_process_polars(
        cls , df : pl.DataFrame , date = None, * , 
        reassign_date_col : str | None = None , check_na_cols = False , 
        syntax : str = 'some df' , reset_index = True , ignored_fields : list[str] | None = None , 
        indent = 1 , vb_level : lit.VerbosityLevel = 'max'
    ) -> pl.DataFrame:
        """process polars dataframe , check empty / all-NA and try reset index"""
        import polars as pl
        if reassign_date_col and date is not None: 
            if isinstance(date, (pl.Expr, pl.Series, list, tuple, np.ndarray)):
                # if date is a list/array, convert it to pl.Series first
                if not isinstance(date, (pl.Expr, pl.Series)):
                    date = pl.Series(reassign_date_col, date)
                df = df.with_columns(date.alias(reassign_date_col))
            else:
                df = df.with_columns(pl.lit(date).alias(reassign_date_col))

        if len(df) == 0:
            if not _quiet_empty(syntax):
                Logger.only_once(f'{syntax} is empty' , mark = f'{syntax} empty' , printer = 'alert1' , indent = indent , vb_level = vb_level)
        else:
            def is_all_na_column(col: pl.Series) -> bool:
                if col.dtype in (pl.Float32, pl.Float64):
                    return col.is_null().all() or col.is_nan().all()
                else:
                    return col.is_null().all()
            all_na_flags = [is_all_na_column(df[col]) for col in df.columns]
            all_na = all(all_na_flags)
            if all_na:
                Logger.only_once(f'{syntax} is all-NA' , mark = f'{syntax} all_na' , printer = 'alert1' , indent = indent , vb_level = vb_level)
            elif check_na_cols and any(all_na_flags):
                na_cols = [col for col, flag in zip(df.columns, all_na_flags) if flag]
                Logger.only_once(f'{syntax} has columns [{na_cols}] all-NA' , mark = f'{syntax} all_cols_na' , 
                                 printer = 'alert1' , indent = indent , vb_level = vb_level)

        if ignored_fields: 
            cols_to_drop = [c for c in ignored_fields if c in df.columns]
            if cols_to_drop:
                df = df.drop(cols_to_drop)
        return df

    @classmethod
    def wrapped_mapper(cls , *mappers : Iterable[Callable[[T], T]] | Callable[[T], T] | None) -> Callable[[T], T]:
        def new_mapper(df : T) -> T:
            return dfHandler.apply_mapper(df , dfHandler.default_mapper , *mappers)
        return new_mapper

    @classmethod
    def apply_mapper(cls , df : T , *mappers : Iterable[Callable[[T], T]] | Callable[[T], T] | None) -> T:
        if len(df) == 0:
            return df

        ret : Any = df
        for mapper in mappers:
            if mapper is None:
                ...
            elif not isinstance(mapper , Iterable):
                ret = mapper(ret)
            else:
                for m in mapper:
                    ret = m(ret)
        return ret
