"""
Abstract base class for all date-keyed data access singletons.

Each concrete subclass wraps a particular database source and presents a
unified date-driven interface with in-memory caching via ``DFCollection``
(pandas) or ``PLDFCollection`` (Polars).

Concrete singletons in this package
------------------------------------
- ``TRADE`` (TradeDataAccess)
- ``RISK``  (RiskModelAccess)
- ``BS / IS / CF / INDI / FINA``  (FDataAccess subclasses)
- ``ANALYST`` (AnalystDataAccess)
- ``MKLINE`` (MinKLineAccess)
- ``EXPO``  (ExposureAccess)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from abc import abstractmethod
from typing import Any, TYPE_CHECKING

from src.proj import CALENDAR , Base , Dates
from src.data.util import INFO , DFCollection , PLDFCollection

if TYPE_CHECKING:
    import polars as pl

__all__ = ['DateDataAccess']

class DateDataAccess(Base.BoundLogger , metaclass=Base.SingletonABC):
    """
    Abstract date-keyed data accessor. Singleton ABC class.

    Class Attributes
    ----------------
    MAX_LEN : int
        Maximum number of dates to keep in each ``DFCollection`` (``-1`` = unlimited).
    DATE_KEY : str
        Column / index name used to store the date.
    DB_SRC : str
        Database source identifier.
    DB_KEYS : dict[str, str]
        Mapping from internal ``data_type`` name to database key.
    LOAD_AS_PL : list[str]
        Data types to be cached as Polars frames (``PLDFCollection``) instead of pandas.
    """
    MAX_LEN = -1
    HARD_MAX_LEN = -1  # Concurrent working set per Polars collection, in distinct dates.
    DATE_KEY = 'date'
    DB_SRC = ''
    DB_KEYS : dict[str , str] = {}
    LOAD_AS_PL : list[str] = []

    def __init__(self , * , indent: int = 1 , vb_level: int = 2 , **kwargs):
        """Initialise one DFCollection (or PLDFCollection) per DB_KEYS entry."""
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.collections : dict[str , DFCollection] = {
            data_type : DFCollection(self.MAX_LEN , self.DATE_KEY) 
            for data_type in self.DB_KEYS.keys() if data_type not in self.LOAD_AS_PL}
        self.pl_collections : dict[str , PLDFCollection] = {
            data_type : PLDFCollection(self.MAX_LEN, self.DATE_KEY, hard_max_len=self.HARD_MAX_LEN,
                                       name=f'{self.DB_SRC}/{self.DB_KEYS[data_type]}')
            for data_type in self.DB_KEYS.keys() if data_type in self.LOAD_AS_PL}
       
    @abstractmethod
    def data_loader(self , date , data_type : str) -> pd.DataFrame | pl.DataFrame | None:
        """
        loader function should return a pandas or Polars DataFrame, or None
        if None is returned , the data will not be added to the collection
        if DataFrame is returned , it will be added to the collection , even if it is empty
        """

    def db_loads_callback(self , df : pd.DataFrame , db_src : str , db_key : str):
        """Populate collections from an already loaded data frame."""

    def clear_all(self):
        """clear all the data in the collection"""
        for data_type in self.collections:
            self._pandas_collection(data_type).clear()
        for collection in self.pl_collections.values():
            collection.clear()

    def truncate(self , data_type : str | None = None):
        """Truncate the cache for ``data_type`` (or all types when None) to ``MAX_LEN``."""
        data_type_list = [data_type] if isinstance(data_type , str) else list(self.DB_KEYS.keys())
        for data_type in data_type_list:
            if data_type in self.collections: 
                self._pandas_collection(data_type).truncate()
            if data_type in self.pl_collections: 
                self.pl_collections[data_type].truncate()

    def _pandas_collection(self, data_type: str) -> DFCollection:
        """Return the partition cache for the current read context."""
        return self.collections[data_type]

    def loads(self , dates : Base.alias.DateType , data_type : str , rename_date_key = None):
        """Bulk-load ``data_type`` for all dates that are not yet cached."""
        # overwrite=True: reload every requested date (double-checked in ``ensure_dates``).
        collection = self.pl_collections[data_type] if data_type in self.pl_collections else self._pandas_collection(data_type)
        collection.ensure_dates(
            dates , lambda d: self.data_loader(d , data_type) , overwrite = True)

    def get(self , date: Base.intDate , data_type : str , field = None , overwrite = False , rename_date_key = None):
        """Return the cached DataFrame for a single ``date``, loading from DB if missing."""
        collection = self._pandas_collection(data_type)
        with collection.reserve_dates(date):
            if overwrite or int(date) not in collection:
                collection.ensure_dates(date, lambda d: self.data_loader(d, data_type), overwrite=overwrite)
            return collection.get(date, field, rename_date_key=rename_date_key)

    def gets(self , dates : Base.intDates , data_type : str , field = None , overwrite = False , rename_date_key = None):
        """Return a multi-date DataFrame for ``data_type``, loading any missing dates from DB."""
        collection = self._pandas_collection(data_type)
        with collection.reserve_dates(dates):
            collection.ensure_dates(dates, lambda d: self.data_loader(d, data_type), overwrite=overwrite)
            return collection.gets(dates, field, rename_date_key=rename_date_key)
    
    def get_pl(self , date: Base.intDate , data_type : str , field = None , overwrite = False , rename_date_key = None):
        """Polars equivalent of ``get`` — returns a ``pl.DataFrame`` from ``PLDFCollection``."""
        collection = self.pl_collections[data_type]
        frame = collection.read_day(date, lambda d: self.data_loader(d, data_type), overwrite=overwrite)
        if frame is None:
            import polars as pl
            return pl.DataFrame()
        return collection.reform_df(frame, field, rename_date_key)

    def gets_pl(self , dates : Base.intDates , data_type : str , field = None , overwrite = False , rename_date_key = None):
        """Polars equivalent of ``gets`` — returns a multi-date ``pl.DataFrame``."""
        collection = self.pl_collections[data_type]
        return collection.read_many(dates, lambda d: self.data_loader(d, data_type), overwrite=overwrite,
                                    field=field, rename_date_key=rename_date_key)

    def pivot_narrow_table(self , df : pd.DataFrame , field : Base.alias.NamesType) -> pd.DataFrame:
        """pivot the dataframe from long to wide"""
        field = field if isinstance(field , str) else Base.ensure_name_list(field , [])
        assert len(field) > 0 , 'field must be a list of at least one field'
        return df.pivot_table(field , 'date' , 'secid')
    
    def get_specific_data(
        self , start : Base.intDate , end : Base.intDate ,
        data_type : str , field : Base.alias.NamesType = None , prev = True , mask = False , pivot = False , drop_old = True ,
        date_step = 1
    ) -> pd.DataFrame:
        """
        High-level accessor that handles the standard point-in-time query pattern.

        1. Generates a trading-day range from ``start`` to ``end``.
        2. Optionally shifts each date back by one trading day (``prev=True``)
           to load the data that was *available* on each date (point-in-time).
        3. Loads all dates via ``gets`` and shifts the index forward to restore
           the original dates.
        4. Optionally applies listing-date masking, pivots to wide format,
           and truncates the underlying cache.

        Parameters
        ----------
        prev : bool
            If True (default), load data from the previous trading day and
            re-label dates back to the query date (classic PIT pattern).
        mask : bool
            Apply ``INFO.mask_list_dt`` to blank pre-listing observations.
        pivot : bool
            Pivot the result to a (date × secid) wide frame.
        drop_old : bool
            Truncate the cache after retrieval to free memory.
        date_step : int
            Stride for the trading-day range, anchored at its final trading day.
        """
        if date_step < 1:
            raise ValueError('date_step must be positive')
        observation_dates = Dates(start, end)
        observation_dates = Dates(observation_dates.dates[::-date_step])
        dates = observation_dates.offset(-1 if prev else 0, type='td', inplace=False)
        remain_field = (['secid'] + Base.ensure_name_list(field , [])) if field else None
        df = self.gets(dates , data_type , remain_field , rename_date_key = 'date')
        if df.empty:
            if pivot:
                return pd.DataFrame(index=pd.Index(observation_dates.dates, name='date'),
                                    columns=pd.Index([], name='secid'))
            return pd.DataFrame(columns=remain_field or []).assign(date=pd.Series(dtype=int),
                secid=pd.Series(dtype=int)).set_index(['date', 'secid'])
        if prev: 
            df = df.reset_index(drop = False)
            df['date'] = CALENDAR.offset(df['date'] , 1 , 'td')
            df = df.set_index('date')
        df = df.set_index('secid' , append = True).sort_index()

        if mask:  
            df = INFO.mask_list_dt(df)
        if pivot: 
            df = self.pivot_narrow_table(df , field)
            if date_step > 1:
                df = df.reindex(observation_dates.dates)
        if drop_old: 
            self.truncate(data_type)
        
        return df
    
    @staticmethod
    def mask_min_finite(df : pd.DataFrame | Any , min_finite_ratio = 0.25):
        """
        Add NaN to columns (or rows in long-format) whose finite-value ratio
        falls below ``min_finite_ratio``.

        Supports both pivoted (date index × secid columns) and long-format
        (MultiIndex ``[date, secid]``) DataFrames.
        """
        if min_finite_ratio <= 0: 
            return df
        assert min_finite_ratio <= 1 , f'min_finite_ratio must be less than or equal to 1 , got {min_finite_ratio}'
        pivoted = df.index.name == 'date' and not isinstance(df.index, pd.MultiIndex)
        if pivoted:
            bad_cols = np.isfinite(df).sum(axis=0) < len(df) * min_finite_ratio
            if not bad_cols.any():
                return df
            df = df.copy()
            df.loc[:, bad_cols] = np.nan
            return df
        secid_values = df.index.get_level_values('secid').values
        min_finite_mask = df.isna().groupby('secid').sum() > df.groupby('secid').count() * min_finite_ratio
        min_finite_mask = np.where(min_finite_mask.reindex(secid_values).fillna(False).values , np.nan , 0)

        return df + min_finite_mask
