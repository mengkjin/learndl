"""
Singleton providing access to static stock listing metadata, name-change history,
and Tushare industry classification for the Chinese A-share universe.

The ``INFO`` singleton is instantiated at import time and loaded from the
``information`` database.  It is the authoritative source for:
- Listing / delisting dates (``description`` table)
- ST / suspended status (``change_name`` table)
- Tushare level-2 industry classification (``industry`` table)
"""
from __future__ import annotations
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.util.industry import industry_labels
from src.data.util.st_history import STHistory
from src.proj import CALENDAR , DB , Base , Logger
from src.proj.db.io.snapshot import snapshot_read_path

__all__ = ['INFO', 'InfoDataAccess', 'use_st_history']

_ST_SOURCE: ContextVar[Callable[[int], pd.DataFrame] | None] = ContextVar('st_source', default=None)
_EXCHANGES = ('SZSE', 'SSE', 'BSE')


def _description() -> pd.DataFrame:
    frame = DB.load('information', 'description', missing_ok=False)
    dates = frame['list_dt']
    frame['list_dt'] = dates.where(~dates.gt(0), dates.clip(lower=CALENDAR.calendar_start()))
    return frame


def _listed(frame: pd.DataFrame, date: int | None, listed: bool, exchange: Iterable[str] | None) -> pd.DataFrame:
    if date is not None:
        frame = frame.loc[frame['list_dt'].le(date) & frame['delist_dt'].gt(date)]
    if listed:
        frame = frame.loc[frame['list_dt'].gt(0)]
    if exchange:
        frame = frame.loc[frame['exchange_name'].isin(exchange)]
    return frame


def _listing_version() -> tuple[Path, int, int, int]:
    path = Path(snapshot_read_path(DB.path('information', 'description')))
    stat = path.stat()
    return path, stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=8)
def _publication_members(date: int, version: tuple[Path, int, int, int]) -> frozenset[int]:
    """Read membership independently of the calculation cache, once per date and file version."""
    frame = _listed(_description(), date, True, _EXCHANGES)
    if _listing_version() != version:
        raise ValueError('Listing description changed during publication check')
    return frozenset(map(int, frame['secid']))


@contextmanager
def use_st_history(end: int, *, history: STHistory | None = None, first_partition: int | None = None):
    """Pin one source for maintenance, or derive status entirely inside a frozen replay."""
    source = history if history is not None else STHistory.load(end)

    @lru_cache(maxsize=16)
    def read(day: int) -> pd.DataFrame:
        expected = source.day(day)
        if first_partition is None or day < first_partition:
            return expected
        actual = DB.load('exposure', 'st', day, missing_ok=False)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        return actual

    token = _ST_SOURCE.set(read)
    try:
        yield
    finally:
        _ST_SOURCE.reset(token)
        read.cache_clear()


class InfoDataAccess(Base.BoundLogger , metaclass=Base.Singleton):
    """
    Date-aware interface to static Chinese A-share stock reference data.

    Loaded once at startup; imported via the module-level ``INFO`` alias.

    Attributes
    ----------
    desc : pd.DataFrame
        Listing descriptions: ``secid``, ``list_dt``, ``delist_dt``,
        ``sec_name``, ``exchange_name``.
    cname : pd.DataFrame
        Name-change history sorted by ``(secid, ann_date, start_date)``,
        used to detect ST and suspension events.
    indus_data : pd.DataFrame
        Industry membership history: ``secid``, ``in_date``, ``out_date``, ``indus``.
    """
    def __init__(self , * , indent: int = 0 , vb_level: int = 1 , **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.initiated = False

    def ensure_initiation(self):
        """ensure the data is initiated"""
        if self.initiated:
            return
        self._desc = _description()

        self._cname : pd.DataFrame | Any = DB.load('information' , 'change_name').query('secid >= 0').rename(columns={'ann_date':'ann_dt'})
        self._cname['entry_dt'] = self._cname['entry_dt'].where(self._cname['entry_dt'] > 0 , self._cname['start_date'])
        self._cname = self._cname.query('secid >= 0').sort_values(['secid', 'ann_dt'])

        from src.data.download.tushare.task.t00_info import ChangeName

        self._st_add = self._cname.loc[self._cname['change_reason'].isin(ChangeName.dangerous_type())].\
            sort_values(['secid','entry_dt','remove_dt']).\
            drop_duplicates(['secid','change_reason','entry_dt'] , keep = 'last').reset_index(drop=True)
        self._st_del = self._cname.loc[self._cname['change_reason'].isin(ChangeName.recover_type())].\
            sort_values(['secid','entry_dt','remove_dt']).\
            drop_duplicates(['secid','change_reason','entry_dt'] , keep = 'first').reset_index(drop=True)

        history = DB.load('information', 'industry', missing_ok=False)
        self._indus_data = history.assign(indus=industry_labels(history)).sort_values(['secid', 'in_date'])

    def clear_all(self):
        """clear all the data"""
        _publication_members.cache_clear()
        self._desc = None
        self._cname = None
        self._indus_data = pd.DataFrame()
        self.initiated = False

    def publication_members(self, date: int) -> frozenset[int]:
        """Expected listed security keys for a complete dated factor partition."""
        return _publication_members(int(date), _listing_version())

    def get_desc(self , date : Base.intDateNone = None , set_index : bool = True , listed = True ,
                 exchange: Iterable[str] | None = _EXCHANGES):
        """
        Return the listing description table, optionally filtered to securities
        that were listed on ``date``.

        Parameters
        ----------
        date : Base.intDateNone
            If given, keep only rows where ``list_dt <= date < delist_dt``.
        set_index : bool
            If True (default) return with ``secid`` as the index.
        listed : bool
            Drop rows where ``list_dt <= 0`` (unlisted stubs).
        exchange : list[str]
            Keep only these exchange codes.
        """
        self.ensure_initiation()
        assert self._desc is not None
        desc = _listed(self._desc, None if date is None else int(date), listed, exchange)
        if set_index: 
            desc = desc.set_index('secid')
        return desc.copy() if desc is self._desc else desc

    def get_secid(self , date : int | None = None) -> np.ndarray:
        """Return a sorted unique array of integer ``secid`` values listed on ``date``."""
        return np.unique(self.get_desc(date , set_index=False)['secid'].to_numpy(int))
    
    def get_list_dt(self , date : Base.intDateNone = None , offset = 0 , keep_columns : list[str] = ['list_dt']):
        """
        Return a secid-indexed DataFrame with a single ``list_dt`` column.

        ``offset`` trading-day offset is applied to each listing date so that
        callers can build look-ahead-free masks (e.g. ``offset=21`` gives a
        21-day post-IPO exclusion window).
        """
        self.ensure_initiation()
        desc = self.get_desc(date)
        if offset != 0: 
            desc['list_dt'] = CALENDAR.offset(desc['list_dt'] , offset , 'td')
        return desc.loc[:,keep_columns].reset_index().drop_duplicates(subset='secid').set_index('secid')

    def list_num_by_date(
        self ,
        dates : Base.intDates ,
        reference_date : Base.intDateNone = None ,
        offset : int | None = None ,
    ):
        """
        Return the number of listed stocks on a date.

        ``offset`` defaults to ``Const.Factor.RISK.list_days`` (CNE5 IPO window)
        so Coverage denominators stay aligned with the risk model universe.
        """
        from src.proj import Const
        self.ensure_initiation()
        if offset is None:
            offset = int(Const.Factor.RISK.list_days)
        list_delist_dt = self.get_list_dt(
            date = reference_date , offset = offset , keep_columns = ['list_dt' , 'delist_dt'] ,
        )
        x = list_delist_dt.to_numpy()[:,None]
        y = CALENDAR.offset(dates , 0 , 'cd')[None,:,None]
        listed = np.all((y - x) * np.array([[[1,-1]]]) > 0 , axis = -1)
        return listed.sum(0)

    def get_st(self , date : Base.intDate):
        """
        Return securities flagged with an abnormal status (ST, suspended, or delisted).

        Filters ``cname`` to rows whose ``change_reason`` is in ``reason``.
        When ``date`` is provided, only the most recent status *as of* ``date``
        is returned (latest ``start_date <= date``), one row per secid.

        Returns a DataFrame with columns: ``secid``, ``entry_dt``, ``remove_dt``, ``ann_dt``.
        """
        self.ensure_initiation()
        date = int(date)
        marked = self._st_add.query('entry_dt <= @date & remove_dt > @date').groupby(['secid','change_reason']).last()
        demarked = self._st_del.query('entry_dt <= @date & remove_dt > @date').\
            groupby('secid')[['entry_dt']].max().rename(columns={'entry_dt':'del_st_dt'})
        marked = marked.merge(demarked , on = 'secid' , how = 'left')
        marked['del_st_dt'] = marked['del_st_dt'].fillna(-1).astype(int)
        marked = marked.query('entry_dt >= del_st_dt').reset_index(drop=False)
        return marked

    def get_data_exclusions(self, date: Base.intDate) -> pd.DataFrame:
        """Exclude effective ST, unresolved names and the independent risk events for data products."""
        day = int(date)
        source = _ST_SOURCE.get()
        if source is not None:
            status = source(day)
        elif DB.path('exposure', 'st', day).is_file():
            status = DB.load('exposure', 'st', day, missing_ok=False)
            if status.empty or not status.date.eq(day).all() or status.secid.duplicated().any():
                raise ValueError(f'Invalid ST keys for {day}')
        else:
            # Early warm-up and selective updates can precede the first published partition.
            status = STHistory.load(day).day(day)
        self.ensure_initiation()
        events = self._st_add
        # Keep advance notices, PT, suspension and delisting. Effective ST itself
        # comes from the short name, even when its change reason was "other".
        active = events.entry_dt.le(day) & events.remove_dt.gt(day)
        advance = events.start_date.gt(day) & events.ann_dt.between(1, day)
        other = events.change_reason.isin(['终止上市', '暂停上市', '退市整理期', 'PT', '高风险警示'])
        extra = events.loc[active & (advance | other)]
        recover = self._st_del
        cleared = recover.loc[recover.entry_dt.le(day) & recover.remove_dt.gt(day)].groupby('secid').entry_dt.max()
        extra = extra.loc[extra.entry_dt.ge(extra.secid.map(cleared).fillna(-1))]
        excluded = status.st.fillna(True) | status.secid.isin(extra.secid)
        return status.loc[excluded, ['secid', 'st']].reset_index(drop=True)

    def get_indus(self , date : Base.intDateNone = None):
        """
        Return the effective Tushare L2 industry classification for each secid.

        Membership includes the last day. Without a date, select open intervals.
        Omit securities with no effective or unambiguous industry.
        Returns a secid-indexed DataFrame with a single ``indus`` column.
        """
        self.ensure_initiation()
        return self._industry_as_of(self._indus_data, date)

    @staticmethod
    def _industry_as_of(history: pd.DataFrame, date: Base.intDateNone) -> pd.DataFrame:
        day = int(date) if date is not None else 99991231
        effective = history.in_date.le(day)
        if 'out_date' in history:
            effective &= history.out_date.ge(day)
        else:
            # Legacy event histories have starts only. The next start supersedes the last.
            starts = history.loc[effective]
            effective = history.in_date.eq(history.secid.map(starts.groupby('secid').in_date.max()))
        result = history.loc[effective, ['secid', 'indus']].drop_duplicates().set_index('secid')
        conflict = result.index.duplicated(keep=False)
        if conflict.any():
            ids = result.index[conflict].unique()
            Logger.only_once(f'Omitting conflicting SW industries on {day}, count={len(ids)}, sample={ids[:5].tolist()}',
                             mark='conflicting_sw_industries', printer='warning')
            result = result.loc[~conflict]
        return result

    def iter_daily_industry(self, dates: Iterable[int]) -> Iterator[tuple[int, pd.DataFrame]]:
        """Load one point-in-time industry history for a batch of requested dates."""
        self.ensure_initiation()
        history = self._indus_data
        for date in dates:
            yield date, self._industry_as_of(history, date)

    def add_indus(self , df : pd.DataFrame , date : Base.intDateNone = None , na_industry_as : Any = None):
        """
        Join the industry classification onto ``df`` via a left join on ``secid``.

        Parameters
        ----------
        df : pd.DataFrame
            Frame with a ``secid`` column or index.
        date : Base.intDateNone
            Point-in-time date for ``get_indus``.
        na_industry_as : scalar, optional
            Fill value for secids without an industry assignment.
        """
        self.ensure_initiation()
        if df.empty:
            return df
        df = df.join(self.get_indus(date) , on = 'secid' , how = 'left')
        if na_industry_as is not None: 
            df['indus'] = df['indus'].fillna(na_industry_as)
        return df

    def get_listed_mask(self , df : pd.DataFrame , list_dt_offset = 21 , reference_date : Base.intDateNone = None):
        """
        Build a NaN mask array (shape same as ``df``) that is NaN before listing.

        Returns a 2-D numpy array of the same shape as ``df`` where cells that
        precede a stock's listing date (plus ``list_dt_offset`` trading days) are
        NaN and all other cells are 0.  Add this to a value DataFrame to blank out
        pre-listing observations.
        """
        self.ensure_initiation()
        list_dt = self.get_list_dt(date = reference_date , offset = list_dt_offset).\
            reindex(df.columns.values).fillna(99991231).astype(int).reset_index()['list_dt']
        df_date = pd.DataFrame(np.tile(df.index.to_numpy()[:, None], (1, df.shape[1])), index=df.index, columns=df.columns)
        return np.where(list_dt > df_date , np.nan , 0)
    
    def mask_list_dt(self , df : pd.DataFrame , mask : bool = True , list_dt_offset : int = 21 , reference_date : int | None = None):
        """
        Add NaN to cells in ``df`` that fall before the stock's listing date.

        Supports both pivoted (date index × secid columns) and long-format
        (MultiIndex ``[date, secid]``) DataFrames.

        Parameters
        ----------
        df : pd.DataFrame
            Values frame.  Shape must match the described formats.
        mask : bool
            If False the function is a no-op.
        list_dt_offset : int
            Trading-day grace period after listing (default: 21 days).
        reference_date : int | None
            Date used to look up listing dates.  Defaults to ``df.index.max()``.
        """
        self.ensure_initiation()
        if not mask: 
            return df
        pivoted = df.columns.name == 'secid' and df.index.name == 'date'
        date_values  = df.index.to_numpy()   if pivoted else df.index.get_level_values('date').to_numpy()
        secid_values = df.columns.to_numpy() if pivoted else df.index.get_level_values('secid').to_numpy()

        if reference_date is None: 
            reference_date = date_values.max()

        list_dt = self.get_list_dt(date = reference_date , offset = list_dt_offset).\
            reindex(secid_values).fillna(99991231).astype(int)['list_dt'].to_numpy()
  
        if pivoted: 
            list_dt = list_dt[None,:]
            df_date = np.tile(date_values[:, None], (1, df.shape[1]))
            list_dt_mask = pd.DataFrame(np.where(df_date < list_dt , np.nan , 0) , index = df.index , columns = df.columns)
        else:
            list_dt_mask = np.where(date_values < list_dt , np.nan , 0)[:,None]
        return df + list_dt_mask

    def secname(self , secid : Base.alias.SecidType):
        """Return a numpy array of security names (``sec_name``) for the given secids."""
        self.ensure_initiation()
        assert self._desc is not None
        secid = Base.ensure_secid(secid)
        return self._desc.drop_duplicates('secid').set_index('secid').reindex(secid)['sec_name'].to_numpy()
    
INFO = InfoDataAccess()
