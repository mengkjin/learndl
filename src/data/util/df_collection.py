"""
Thread-safe, date-keyed in-memory cache for pandas and Polars DataFrames.

Classes
-------
DFCollection
    Pandas-backed cache.  Internally stores per-date frames in
    ``data_frames`` and lazily merges them into ``long_frame`` on
    multi-date queries.
PLDFCollection
    Polars-backed cache.  Each date is stored as a separate
    ``pl.DataFrame``; multi-date access via ``pl.concat``.

Both classes inherit the thread-safe ``add`` / ``get`` / ``gets`` /
``truncate`` interface from the abstract base ``_df_collection``.
Each instance uses its own ``threading.Lock`` (no cross-instance ordering).
"""
from __future__ import annotations
import threading
import warnings
import numpy as np
import pandas as pd
import polars as pl

from abc import ABC , abstractmethod
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, overload

from src.proj import Base , Dates

__all__ = ['DFCollection' , 'PLDFCollection']

class _df_collection(ABC):
    """
    Abstract base for thread-safe date-keyed DataFrame caches.

    Subclasses implement ``add_one_day``, ``get_one_day``, and
    ``get_multiple_days`` for their specific backend (pandas or Polars).

    Parameters
    ----------
    max_len : int
        Maximum number of dates to retain.  ``-1`` means unlimited.
    date_key : str | None
        Column / index name used to store the date.  Defaults to
        ``'inner_date_key'`` when not provided.
    """
    def __init__(self , max_len : int = -1 , date_key : str | None = None) -> None:
        # Per-instance lock: TRADE / FINA / EXPO caches can load in parallel across collections.
        self._lock = threading.Lock()
        self.max_len = max_len
        self.dates : list[int] = []
        self.last_added_date = -1
        self.date_key : str = date_key if date_key else 'inner_date_key'

        self.data_frames : dict[int , pd.DataFrame | pl.DataFrame] = {}
        self.long_frame : pd.DataFrame | Any = pd.DataFrame()

    @abstractmethod
    def add_one_day(self , date : int , df : pd.DataFrame | pl.DataFrame) -> None:
        """add a DataFrame with given (1) date"""

    @abstractmethod
    def get_one_day(self , date : int , field = None ,
                    rename_date_key : str | None = 'date') -> pd.DataFrame | pl.DataFrame:
        """get a DataFrame with given (1) date , fields and set_index"""

    @abstractmethod
    def get_multiple_days(self , dates : Base.intDates , field = None ,
                          rename_date_key : str | None = 'date' , copy = False) -> pd.DataFrame | pl.DataFrame:
        """get a DataFrame with given (many) dates , fields and set_index"""

    def __repr__(self):
        """Show class name, max_len, and the number of cached dates."""
        return f'{self.__class__.__name__}(max_len={self.max_len} , dates num={len(self.dates)})'

    def __bool__(self):
        """True if at least one date has been added."""
        return bool(self.dates)

    def __len__(self):
        """Number of dates currently cached."""
        return len(self.dates)

    def __contains__(self , date : Base.intDate):
        """Support ``date in collection`` membership test (reads ``dates`` under lock)."""
        with self._lock:
            return int(date) in self.dates

    @property
    def last_added_data(self):
        """return the last added df"""
        with self._lock:
            # Do not call ``get()`` here — it would re-acquire ``_lock`` (non-reentrant).
            df = self.get_one_day(self.last_added_date)
            return self.reform_df(df , rename_date_key = 'date')

    def date_diffs(self , dates : Base.alias.DateType , overwrite = False):
        """
        Return dates that are not yet cached.

        Parameters
        ----------
        dates : array-like
            Candidate dates.
        overwrite : bool
            If True, return ``dates`` unchanged (treat all as missing).
        """
        dates = Dates(dates)
        # Snapshot ``dates`` under lock so concurrent add/truncate cannot skew the diff.
        with self._lock:
            return dates if overwrite else dates.diff(self.dates)

    def ensure_dates(
        self ,
        dates : Base.alias.DateType ,
        loader : Callable[[int], pd.DataFrame | pl.DataFrame | None] ,
        overwrite : bool = False ,
    ) -> None:
        """
        Load missing dates via ``loader`` using double-checked locking.

        DB I/O runs outside the lock; only cache insertion is serialized. Another
        thread may load the same date first — the second insert is skipped.
        """
        dates = Dates(dates)
        for date in dates:
            with self._lock:
                if not overwrite and date in self.dates:
                    continue
            df = loader(date)
            if df is None:
                continue
            with self._lock:
                if overwrite or date not in self.dates:
                    if date not in self.dates:
                        self.dates.append(date)
                        self.last_added_date = date
                    self.add_one_day(date , df)

    def get(self , date : Base.intDate , field = None , rename_date_key : str | None = 'date'):
        """get a DataFrame with given (1) date , fields and set_index"""
        with self._lock:
            date = int(date)
            df = self.get_one_day(date)
            df = self.reform_df(df , field , rename_date_key = rename_date_key)
            return df

    def gets(self , dates : Base.alias.DateType , field = None , rename_date_key : str | None = 'date' , copy = False):
        """get a DataFrame with given (many) dates , fields and set_index"""
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame(columns = self.columns())
        with self._lock:
            assert self.max_len <= -1 or dates.size <= self.max_len , f'No more than {self.max_len} dates , got {dates.size}'
            df = self.get_multiple_days(dates)
            df = self.reform_df(df , field , rename_date_key = rename_date_key)
            if copy:
                df = deepcopy(df)
        return df

    def add(self , date : Base.intDate , df : pd.DataFrame | pl.DataFrame | None):
        with self._lock:
            if df is not None and date not in self.dates:
                date = int(date)
                self.dates.append(date)
                self.last_added_date = date
                self.add_one_day(date , df)

    def clear(self):
        """clear the df collection"""
        with self._lock:
            self.dates = []
            self.last_added_date = -1
            self.data_frames.clear()
            self.long_frame = pd.DataFrame()

    def add_long_frame(self , long_frame : pd.DataFrame):
        """
        Bulk-insert a pre-built long-format DataFrame into the cache.

        Existing rows for dates already present in ``long_frame`` are
        replaced; new dates are appended and the result is kept sorted.
        """
        if long_frame.empty:
            return
        # Must hold ``_lock`` — same as ``gets`` / ``to_long_frame`` (used from parallel factor jobs).
        with self._lock:
            long_frame = long_frame.reset_index([i for i in long_frame.index.names if i] , drop = False).dropna(how = 'all').set_index(self.date_key)
            if self.long_frame.empty:
                self.long_frame = long_frame
            else:
                df0 = self.long_frame.loc[~self.long_frame.index.isin(long_frame.index)]
                self.long_frame = pd.concat([df0 , long_frame])
            self.long_frame = self.long_frame.sort_index(kind='stable')
            for d in pd.Index(self.long_frame.index).astype(np.int64).unique():
                d = int(d)
                if d not in self.dates:
                    self.dates.append(d)
                    self.last_added_date = d
                self.data_frames.pop(d , None)

    def _truncate(self, protected=()):
        """truncate the df collection to the max_len , reorder the dates"""
        if len(self) > self.max_len > 0:
            keep = set(sorted(self.dates)[-self.max_len:]).union(protected).intersection(self.dates)
            if len(keep) >= len(self.dates):
                return
            self.dates = sorted(keep)
            for key in self.data_frames.keys() - keep:
                del self.data_frames[key]
            if isinstance(self.long_frame, pd.DataFrame) and not self.long_frame.empty:
                if self.long_frame.index.name == self.date_key:
                    self.long_frame = self.long_frame.loc[self.long_frame.index.isin(keep)].copy()
                elif self.date_key in self.long_frame.columns:
                    self.long_frame = self.long_frame.loc[self.long_frame[self.date_key].isin(keep)].copy()
            if self.last_added_date not in self.dates:
                self.last_added_date = self.dates[-1]

    def truncate(self):
        with self._lock:
            self._truncate()

    @overload
    def reform_df(self, df: pd.DataFrame, field=None, rename_date_key=None) -> pd.DataFrame: ...
    @overload
    def reform_df(self, df: pl.DataFrame, field=None, rename_date_key=None) -> pl.DataFrame: ...
    def reform_df(self , df : pd.DataFrame | pl.DataFrame , field = None , rename_date_key = None):
        """
        reform a DataFrame with given fields and set_index
        rename_date_key : if not None , rename the date_key column to the given name
        """
        if len(df) > 0 and field is not None:
            if isinstance(field , str):
                field = [field]
            assert np.isin(field , df.columns).all() , f'{field} should be in df.columns : {df.columns}'
            if isinstance(df , pd.DataFrame):
                df = pd.DataFrame(columns = pd.Index([self.date_key , *field])).set_index(self.date_key) if df.empty else df.loc[:,field]
            elif isinstance(df , pl.DataFrame):
                if self.date_key not in field:
                    field.append(self.date_key)
                df = df.select(field)

        if rename_date_key and rename_date_key != self.date_key:
            assert rename_date_key not in df.columns , f'{rename_date_key} should not be in df.columns : {df.columns}'
            if isinstance(df , pd.DataFrame):
                df = df.rename(index = {self.date_key:rename_date_key})
            elif isinstance(df , pl.DataFrame):
                df = df.rename({self.date_key:rename_date_key})

        return df

    def columns(self):
        with self._lock:
            if not self.dates:
                return []
            if isinstance(self.long_frame, pd.DataFrame) and len(self.long_frame.columns):
                return self.long_frame.columns.tolist()
            columns = next(iter(self.data_frames.values())).columns if self.data_frames else []
            return columns if isinstance(columns , list) else columns.tolist()

class DFCollection(_df_collection):
    """
    Pandas-backed date-keyed DataFrame cache.

    Incoming frames are stored individually in ``data_frames`` keyed by date.
    On the first multi-date read, all buffered frames are merged into
    ``long_frame`` (a single sorted pandas DataFrame indexed by ``date_key``)
    and ``data_frames`` is cleared.  Subsequent single-date reads check
    ``long_frame`` first for O(1) slice access.
    """
    def __init__(self , max_len : int = -1 , date_key : str | None = None) -> None:
        super().__init__(max_len , date_key)
        self.data_frames : dict[int , pd.DataFrame] = {}
        self.long_frame : pd.DataFrame = pd.DataFrame()
        self._reserved: Counter[int] = Counter()

    @contextmanager
    def reserve_dates(self, dates: Base.alias.DateType):
        """Keep an in-flight read's dates resident between loading and slicing."""
        requested = set(map(int, Dates(dates)))
        with self._lock:
            self._reserved.update(requested)
        try:
            yield
        finally:
            with self._lock:
                self._reserved.subtract(requested)
                for day in requested:
                    if self._reserved[day] == 0:
                        del self._reserved[day]

    def truncate(self):
        with self._lock:
            self._truncate(self._reserved)

    def get(self , date : Base.intDate , field = None , rename_date_key : str | None = 'date') -> pd.DataFrame | Any:
        return super().get(date , field , rename_date_key)

    def gets(self , dates : Base.alias.DateType , field = None , rename_date_key : str | None = 'date' , copy = False) -> pd.DataFrame | Any:
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame()
        return super().gets(dates , field , rename_date_key , copy)

    def add_one_day(self , date : int , df : pd.DataFrame | pl.DataFrame):
        """add a DataFrame with given (1) date"""
        if isinstance(df, pl.DataFrame):
            df = df.to_pandas()
        df = df.reset_index([i for i in df.index.names if i] , drop = False).\
            assign(**{self.date_key:date}).set_index(self.date_key).dropna(how = 'all')
        self.data_frames[date] = df

    def get_one_day(self , date : Base.intDate) -> pd.DataFrame:
        """get a DataFrame with given (1) date , fields and set_index"""
        if date not in self.dates:
            return pd.DataFrame()
        if date in self.data_frames:
            df = self.data_frames[int(date)]
        else:
            df = self.long_frame.loc[date:date]
        return df

    def get_multiple_days(self , dates : Base.intDates):
        """get a DataFrame with given (many) dates , fields and set_index"""
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame(columns = self.columns())
        self.to_long_frame()
        df = self.long_frame.loc[dates.min:dates.max]
        if df.index.unique().isin(dates.dates).all():
            return df
        return df.loc[df.index.isin(dates.dates)]

    def to_long_frame(self):
        """
        Flush the per-date ``data_frames`` dict into ``long_frame``.

        Merges all buffered per-date frames with any existing ``long_frame``
        content, sorts by the date index, and clears ``data_frames``.
        No-op if there are no buffered frames.

        Note: called automatically by ``get_multiple_days``; callers do not
        normally need to invoke this directly.
        """
        dates_to_do = list(self.data_frames.keys())
        if len(dates_to_do) == 0:
            return

        df0 = self.long_frame.loc[~self.long_frame.index.isin(dates_to_do)]
        frames = [df0, *self.data_frames.values()]
        dfs = [df for df in frames if not df.empty]
        if not dfs:
            dfs = frames[1:]
        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=FutureWarning)
            self.long_frame = pd.concat(dfs).sort_index(kind='stable')
        self.data_frames.clear()

class PLDFCollection(_df_collection):
    """
    Polars-backed date-keyed DataFrame cache.

    Each date's data is stored as an independent ``pl.DataFrame`` in
    ``data_frames``.  Multi-date reads use ``pl.concat`` (vertical) over
    the requested dates. Pandas inputs are converted when added.
    """
    def __init__(self, max_len: int = -1, date_key: str | None = None, *,
                 hard_max_len: int = -1, name='Polars cache') -> None:
        super().__init__(max_len , date_key)
        if hard_max_len >= 0 and max_len > hard_max_len:
            raise ValueError('Polars cache retention must fit within its hard date limit')
        self.hard_max_len = hard_max_len
        self.name = name
        self.data_frames : dict[int , pl.DataFrame] = {}
        self._reserved = Counter()
        self._loading = set()
        self._loaded = threading.Condition(self._lock)

    @contextmanager
    def _read_days(self, dates, loader, overwrite):
        """Reserve the whole request before I/O, including capacity claimed by other readers."""
        requested = set(dates)
        with self._lock:
            if self.hard_max_len >= 0:
                working = requested | self._reserved.keys()
                if len(working) > self.hard_max_len:
                    raise MemoryError(
                        f'{self.name} hard date limit {self.hard_max_len} exceeded: {len(working)} distinct dates '
                        f'({len(requested)} requested, {len(self._reserved)} already reserved).'
                    )
                # Make room before reading, even for an admissible full-size batch after a warm cache.
                self._evict_idle(len(working | self.data_frames.keys()) - self.hard_max_len, working)
            self._reserved.update(requested)
        try:
            yield [self._load_day(date, loader, overwrite) for date in dates]
        finally:
            with self._lock:
                for date in requested:
                    self._reserved[date] -= 1
                    if not self._reserved[date]:
                        del self._reserved[date]
                self._trim_to_retention()

    def _evict_idle(self, count, protected):
        """Called with the lock held. Release oldest insertions first, including during backwards scans."""
        if count <= 0:
            return
        for day in self.dates:
            if day not in protected:
                del self.data_frames[day]
                count -= 1
                if count == 0:
                    break
        self.dates = list(self.data_frames)
        if self.last_added_date not in self.data_frames:
            self.last_added_date = self.dates[-1] if self.dates else -1

    def _trim_to_retention(self):
        if self.max_len >= 0:
            self._evict_idle(len(self.data_frames) - self.max_len, self._reserved)

    def truncate(self):
        with self._lock:
            self._trim_to_retention()

    def _load_day(self, date, loader, overwrite):
        with self._loaded:
            self._loaded.wait_for(lambda: date not in self._loading)
            if not overwrite and date in self.data_frames:
                return self.data_frames[date]
            self._loading.add(date)
        try:
            frame = loader(date)
            with self._lock:
                if frame is not None:
                    self._store_day(date, frame)
                return self.data_frames.get(date)
        finally:
            with self._loaded:
                self._loading.remove(date)
                self._loaded.notify_all()

    def read_day(self, date, loader, *, overwrite=False):
        with self._read_days((int(date),), loader, overwrite) as frames:
            return frames[0]

    def read_many(self, dates, loader, *, overwrite=False, field=None, rename_date_key=None):
        dates = tuple(map(int, Dates(dates)))
        if not dates:
            return pl.DataFrame()
        with self._read_days(dates, loader, overwrite) as frames:
            available = []
            for date, frame in zip(dates, frames):
                if frame is None:
                    raise KeyError(date)
                available.append(frame)
            populated = [frame for frame in available if not frame.is_empty()]
            result = pl.concat(populated) if populated else available[0]
            return self.reform_df(result, field, rename_date_key)

    def ensure_dates(self, dates, loader, overwrite=False):
        with self._read_days(tuple(map(int, Dates(dates))), loader, overwrite):
            pass

    def add(self, date, df):
        if df is not None:
            self.read_day(date, lambda _: df)

    def add_one_day(self, date, df):
        self.read_day(date, lambda _: df, overwrite=True)

    def add_long_frame(self, long_frame: pd.DataFrame):
        if long_frame.empty:
            return
        keys = (long_frame.index.get_level_values(self.date_key) if self.date_key in long_frame.index.names
                else long_frame[self.date_key])
        groups = long_frame.groupby(keys, sort=False)
        self.ensure_dates(keys.unique(), groups.get_group, overwrite=True)

    def retain_dates(self, keep):
        """Release minute inputs outside the upcoming calculation window."""
        with self._lock:
            self.dates = [day for day in self.dates if day in keep]
            for day in self.data_frames.keys() - keep:
                del self.data_frames[day]
            if self.last_added_date not in self.data_frames:
                self.last_added_date = self.dates[-1] if self.dates else -1

    def get(
        self , date : Base.intDate , field = None , 
        rename_date_key : str | None = 'date'
    ) -> pl.DataFrame | Any:
        return super().get(date , field , rename_date_key)

    def gets(
        self , dates : Base.alias.DateType , field = None , 
        rename_date_key : str | None = 'date' , copy = False
    ) -> pl.DataFrame | Any:
        dates = Dates(dates)
        if dates.empty:
            return pl.DataFrame()
        # A concurrent batch may legitimately have more dates resident than the retention target.
        with self._lock:
            if self.hard_max_len >= 0 and len(dates) > self.hard_max_len:
                raise MemoryError(f'{self.name} hard date limit {self.hard_max_len} exceeded: {len(dates)} requested')
            frame = self.reform_df(self.get_multiple_days(dates), field, rename_date_key)
            return deepcopy(frame) if copy else frame

    def get_one_day(self , date : int) -> pl.DataFrame:
        """get a DataFrame with given (1) date , fields and set_index"""
        if date not in self.dates:
            return pl.DataFrame()
        pldf = self.data_frames[date]
        return pldf

    def get_multiple_days(self , dates : Base.intDates):
        """get a DataFrame with given (many) dates , fields and set_index"""
        dates = Dates(dates)
        if dates.empty:
            return pl.DataFrame()
        frames = [self.data_frames[date] for date in dates]
        populated = [frame for frame in frames if not frame.is_empty()]
        return pl.concat(populated, how='vertical') if populated else frames[0]

    def _store_day(self , date : int , df : pd.DataFrame | pl.DataFrame):
        pldf = df if isinstance(df, pl.DataFrame) else pl.from_pandas(
            df, include_index=any(df.index.names))
        pldf = pldf.with_columns(pl.repeat(date, pl.len()).alias(self.date_key))
        if date not in self.data_frames:
            self.dates.append(date)
            self.last_added_date = date
        self.data_frames[date] = pldf
