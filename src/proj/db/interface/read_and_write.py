"""Load, save, and path helpers for versioned tables under ``PATH.data`` (feather/parquet, tar, parallel IO)."""
from __future__ import annotations

import pandas as pd

from typing import TYPE_CHECKING
from pathlib import Path

from src.proj.core import intDatesNone , lit
from src.proj.db.basic import dfHandler
from src.proj.db.io.dataframe import (
    dfIOHandler , save_df , load_df , load_df_pl , 
    PandasAccelerator , PolarsAccelerator
)
from src.proj.db.io.vendor_versions import legacy_rows, legacy_rows_pl
from .db_path import DBPath

if TYPE_CHECKING:
    import polars as pl
    
__all__ = ['dfIOHandler' , 'save' , 'load' , 'loads' , 'load_pl' , 'loads_pl']

def save(
    df : pd.DataFrame | pl.DataFrame | None , 
    db_src : str , db_key : str , date = None , *, 
    overwrite = True , indent = 1 , vb_level : lit.VerbosityLevel = 1 , reason : str = ''
) -> bool:
    """
    Save data to database
    Parameters  
    ----------
    df: pd.DataFrame | pl.DataFrame | None
        data to be saved
    db_src: str
        database source name , or export source name
    db_key: str
        database key , or export key name
    date: int, default None
        date to be saved, if the db is by date, date is required
    """
    db_path = DBPath(db_src , db_key)
    mark = save_df(
        df , db_path.path_exact(date) , overwrite = overwrite , 
        prefix = f'{db_src.title()} {reason}' if reason else db_key , 
        indent = indent , vb_level = vb_level)
    db_path.clear_date_cache()
    return mark


def _read_path(
    db_path: DBPath, date: int | None, *, use_alt: bool, closest: bool,
    missing_ok: bool, indent: int, vb_level: lit.VerbosityLevel,
) -> Path | None:
    path = db_path.existing_path(date, use_alt=use_alt, closest=closest, indent=indent, vb_level=vb_level)
    if path is None and not missing_ok:
        raise FileNotFoundError(db_path.path_exact(date))
    return path

def load(
    db_src : str , db_key : str , date : int | None = None , *, 
    key_column = None , use_alt = False , closest = False , 
    missing_ok = True , indent = 1 , vb_level : lit.VerbosityLevel = 1 , vendor_history: bool = False , **kwargs
) -> pd.DataFrame: 
    """
    Load data from database
    Parameters
    ----------
    db_src: str
        database source name , or export source name (etc. pred , factor , market_factor , factor_stats_daily , factor_stats_weekly)
    db_key: str
        database key , or export key name
    date: int, default None
        date to be loaded , if the db is by date , date is required
    key_column: str, default None
        date column name , if submitted , the date will be assigned to this column
    silent: default False
        if True, no message will be printed
    kwargs: kwargs for process_df
        missing_ok: bool, default True
            if True, return empty dataframe if the file does not exist
        ignored_fields: list, default []
            fields to be dropped , consider ['wind_id' , 'stockcode' , 'ticker' , 's_info_windcode' , 'code']
        reset_index: bool
            Retained for callers of the legacy option. Stored keys are always columns.
    """
    db_path = DBPath(db_src , db_key)
    path = _read_path(db_path, date, use_alt=use_alt, closest=closest, missing_ok=missing_ok,
                      indent=indent, vb_level=vb_level)
    df = load_df(path, missing_ok=missing_ok, key_column=None) if path is not None else pd.DataFrame()
    if db_path.src == 'financial' and not vendor_history:
        df = legacy_rows(df)
    df = dfHandler.load_process_pandas(df , date , reassign_date_col = key_column , syntax = db_path.syntax(date) , indent = indent , vb_level = vb_level , **kwargs)
    return df

def load_pl(
    db_src : str , db_key : str , date : int | None = None , *, 
    key_column = None , use_alt = False , closest = False , 
    missing_ok = True , indent = 1 , vb_level : lit.VerbosityLevel = 1 , vendor_history: bool = False , **kwargs
) -> pl.DataFrame: 
    """load dataframe from database but use polars to load"""
    import polars as pl

    db_path = DBPath(db_src , db_key)
    path = _read_path(db_path, date, use_alt=use_alt, closest=closest, missing_ok=missing_ok,
                      indent=indent, vb_level=vb_level)
    df = load_df_pl(path, missing_ok=missing_ok, key_column=None) if path is not None else pl.DataFrame()
    if db_path.src == 'financial' and not vendor_history:
        df = legacy_rows_pl(df)
    df = dfHandler.load_process_polars(
        df , date , reassign_date_col = key_column , syntax = db_path.syntax(date) , 
        indent = indent , vb_level = vb_level , **kwargs)
    return df

def loads(
    db_src : str , db_key : str , dates : intDatesNone = None , 
    start : int | None = None , end : int | None = None , *,
    key_column = 'date' , override_existing_key = False , use_alt = False , closest = False ,
    accelerator : PandasAccelerator | None = 'thread' , 
    indent = 1 , vb_level : lit.VerbosityLevel = 1 , vendor_history: bool = False , **kwargs
) -> pd.DataFrame:
    """load multiple dates from database"""
    if 'fill_datavendor' in kwargs:
        raise TypeError('fill_datavendor was removed. Omit it for table reads or use DataBlock.load_from_db to fill the trade cache.')
    assert DBPath.ByDate(db_src) , f'{db_src}.{db_key} is a name database, use load instead'
    db_path = DBPath(db_src , db_key)
    paths = db_path.get_paths(dates , start , end , use_alt = use_alt , closest = closest)
    if not paths:
        return pd.DataFrame()
    df = load_df(paths, key_column=key_column, override_existing_key=override_existing_key, accelerator=accelerator)
    if db_path.src == 'financial' and not vendor_history:
        df = legacy_rows(df)
    df = dfHandler.load_process_pandas(df , syntax = db_path.syntax(dates) , indent = indent , vb_level = vb_level , **kwargs)
    return df

def loads_pl(
    db_src : str , db_key : str , dates : intDatesNone = None , 
    start : int | None = None , end : int | None = None , *,
    key_column : str | None = 'date' , override_existing_key = False , use_alt = False , closest = False ,
    accelerator : PolarsAccelerator | None = 'thread' , 
    indent = 1 , vb_level : lit.VerbosityLevel = 1 , vendor_history: bool = False , **kwargs
) -> pl.DataFrame:
    """load multiple dates from database but use polars to load"""
    if 'fill_datavendor' in kwargs:
        raise TypeError('fill_datavendor was removed. Omit it for table reads or use DataBlock.load_from_db to fill the trade cache.')
    assert DBPath.ByDate(db_src) , f'{db_src}.{db_key} is a name database, use load_pl instead'
    import polars as pl
    db_path = DBPath(db_src , db_key)
    paths = db_path.get_paths(dates , start , end , use_alt = use_alt , closest = closest)
    if not paths:
        return pl.DataFrame()
    df = load_df_pl(paths , key_column = key_column , override_existing_key = override_existing_key , accelerator = accelerator)
    if db_path.src == 'financial' and not vendor_history:
        df = legacy_rows_pl(df)
    df = dfHandler.load_process_polars(df , syntax = db_path.syntax(dates) , indent = indent , vb_level = vb_level , **kwargs)
    return df
