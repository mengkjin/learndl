"""
Tushare data fetcher base classes and paginated iterator.

``TushareFetcher`` is the abstract base for all concrete data fetcher classes.
Subclasses set ``DB_TYPE``, ``DB_SRC``, ``DB_KEY``, and ``UPDATE_FREQ`` and
implement ``get_data(date)``; they are auto-registered by ``TushareFetcherMeta``.

``TushareIterateFetcher`` handles paginated API calls with breakpoint/resume
support: partial results are saved as ``.feather`` files so that interrupted
fetches can be resumed rather than restarted.

Concrete fetcher base classes
------------------------------
``InfoFetcher``        — static info tables (no date dimension)
``TimeSeriesFetcher``  — date-series tables (one row per date)
``TradeDataFetcher``   — daily market data
``DayFetcher``         — per-date incremental updates
``WeekFetcher``        — weekly updates
``MonthFetcher``       — monthly updates
``FinaFetcher``        — financial statement tables
``RollingFetcher``     — range-fetch with per-date splitting
"""
from __future__ import annotations
import shutil
import time
from hashlib import sha256
import numpy as np
import pandas as pd
from requests.exceptions import Timeout as RequestTimeout

from abc import abstractmethod , ABCMeta
from importlib import import_module
from pathlib import Path
from typing import Any , Literal , TypeVar , TypeAlias
from collections.abc import Callable

from src.proj import MACHINE , PATH , CALENDAR , Dates , DB , Base , Save , Load 
from src.proj.util.functional.handler import retry_call
from .core import TS

__all__ = [
    'IterateFetchPageLimit', 'TushareIterateFetcher', 'TushareOffsetError',
    'TushareFetcher' , 'InfoFetcher' , 'TimeSeriesFetcher' , 
    'TradeDataFetcher' , 'DayFetcher' , 'WeekFetcher' , 'MonthFetcher' , 
    'FinaFetcher' , 'RollingFetcher']

T = TypeVar('T')
TushareDbTarget : TypeAlias = Literal['info' , 'time_series' , 'date' , 'fina' , 'rolling' , 'fundport' , '']

class _InvalidResponse(ValueError):
    """No data received. A retry can reuse the validated prefix."""


class TushareOffsetError(ValueError):
    """The endpoint needs a smaller, explicitly partitioned query."""


class IterateFetchPageLimit(Exception):
    """Paginated fetch stored ``max_fetch_times`` frames and the next page is still non-empty."""

class TushareFetcherMeta(ABCMeta):
    """meta class of TushareFetcher , check if the subclass is valid and register all subclasses without abstract methods"""
    registry : dict[str , type[TushareFetcher] | Any] = {}
    def __new__(cls , name , bases , dct):
        new_cls = super().__new__(cls , name , bases , dct)
        abstract_methods = getattr(new_cls , '__abstractmethods__' , None)
        if not abstract_methods and not name.startswith('_'):
            assert name not in cls.registry or cls.registry[name].__module__ == new_cls.__module__ , \
                f'{name} in module {new_cls.__module__} is duplicated within {cls.registry[name].__module__}'
            
            db_type = getattr(new_cls , 'DB_TYPE' , '')
            db_src = getattr(new_cls , 'DB_SRC' , '')
            db_key = getattr(new_cls , 'DB_KEY' , '')
            update_freq = getattr(new_cls , 'UPDATE_FREQ' , '')
            assert db_type , f'{name} DB_TYPE must be set'
            assert db_src , f'{name} DB_SRC must be set'
            assert db_key , f'{name} DB_KEY must be set'
            assert update_freq , f'{name} UPDATE_FREQ must be set'
            if db_type in ['info' , 'time_series']:
                assert DB.DBPath.ByName(db_src) , (db_type , db_src , db_key)
            elif db_type in ['date' , 'fina' , 'rolling' , 'fundport']:
                assert DB.DBPath.ByDate(db_src) , (db_type , db_src , db_key)
            else:
                raise KeyError(db_type)
            cls.registry[name] = new_cls

        return new_cls

class TushareIterateFetcher(Base.BoundLogger):
    """
    Paginated Tushare API fetcher with breakpoint/resume support.

    Fetches pages of ``limit`` rows at a time, accumulating results into
    ``.feather`` files.  On the next invocation the breakpoint metadata is
    checked: if the saved data is not older than ``survival_time`` hours,
    the offset picks up where it left off rather than re-fetching from page 1.
    Older breakpoint directories under the cache root, including other
    parameter folders, are deleted instead of left on disk.

    Typical use: pass as a helper inside a ``TushareFetcher.get_data(date)``
    implementation to handle large paginated tables (e.g. analyst reports).
    """
    base_path : Path = PATH.cache.joinpath('tushare_fetcher_breakpoint')
    survival_time : int = 4 # in hours

    def __init__(
        self , fetcher_name : str , tushare_api : Callable[..., T] , limit : int = 2000 , * ,
        max_fetch_times : int = -1 , breakpoint : bool = True ,
        checkpoint: Callable[[], None] | None = None, validate_page: Callable[[pd.DataFrame], None] | None = None,
        max_offset: int | None = None, request_name: str | None = None, already_locked: bool = False,
        verify_continuity: bool = True, resume_identity: str | None = None,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):
        """
        Parameters
        ----------
        fetcher_name : str
            Used to namespace the breakpoint directory.
        tushare_api : Callable
            The Tushare API function to call (e.g. ``TS.api.stk_holdertrade``).
        limit : int
            Page size for each paginated API call.
        max_fetch_times : int
            Cap on pages stored in this call. Pages restored from a breakpoint
            do not count. ``-1`` means unlimited. Hitting the cap saves the
            breakpoint and raises ``IterateFetchPageLimit``; the next call resumes.
        breakpoint : bool
            Enable breakpoint/resume (default True).
        """
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.fetcher_name = fetcher_name
        self.tushare_api = tushare_api

        if limit < (2 if verify_continuity else 1):
            raise ValueError('Page size too small to advance')
        self.checkpoint = checkpoint
        self.validate_page = validate_page
        self.max_offset = max_offset
        self.already_locked = already_locked
        self.resume_identity = resume_identity
        self.overlap = int(verify_continuity)
        self.limit = limit
        self.max_fetch_times = max_fetch_times
        self.kwargs = kwargs

        self.breakpoint = breakpoint
        self.cache_root = self.base_path

        self.api_name = request_name or TS.get_func_name(self.tushare_api)
        kwargs_str = '_'.join([f'{k}={v}' for k, v in sorted(self.kwargs.items() , key = lambda x: x[0])])
        self.breakpoint_path = self.base_path.joinpath(self.fetcher_name , self.api_name , kwargs_str)

    def __repr__(self):
        return f'Breakpoint of {self.fetcher_name} / {self.api_name}(limit={self.limit})'

    @property
    def metadata_path(self):
        return self.breakpoint_path.joinpath('metadata.json')

    def write_metadata(self , metadata : dict , overwrite : bool = False):
        if not self.breakpoint:
            return
        PATH.dump_json(metadata , self.metadata_path , overwrite = overwrite)

    def append_metadata(self , metadata : dict):
        old_metadata = self.load_metadata()
        old_metadata.update(metadata)
        self.write_metadata(old_metadata , overwrite = True)

    def load_metadata(self):
        if not self.breakpoint or not self.metadata_path.exists():
            return {}
        return PATH.read_json(self.metadata_path)

    def init_path(self):
        if not self.breakpoint:
            return
        self.breakpoint_path.mkdir(parents=True, exist_ok=True)

    def remove_path(self):
        """Delete this breakpoint directory and any empty parent folders."""
        if not self.breakpoint:
            return
        self._remove_tree(self.breakpoint_path)
        self._prune_empty(self.cache_root)

    @staticmethod
    def _remove_tree(path : Path):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()

    @classmethod
    def _prune_empty(cls , root : Path):
        """Remove empty directories under ``root`` without removing ``root`` itself."""
        if not root.exists():
            return
        directories = sorted(
            (path for path in root.rglob('*') if path.is_dir()) ,
            key = lambda path: len(path.parts) , reverse = True)
        for directory in directories:
            try:
                directory.rmdir()
            except OSError:
                continue

    @classmethod
    def sweep_expired(cls , cache_root : Path | None = None):
        """Delete breakpoint folders older than ``survival_time``.

        A folder is stale when its ``expiration_date`` has passed, its metadata
        cannot be read, or it has page files but no metadata and every file is
        older than ``survival_time``. Empty parent folders are removed too.
        """
        root = cache_root or cls.base_path
        if not root.exists():
            return
        now = CALENDAR.now().timestamp()
        for metadata_path in list(root.rglob('metadata.json')):
            directory = metadata_path.parent
            if not directory.exists():
                continue
            try:
                metadata = PATH.read_json(metadata_path)
            except Exception as exc:
                cls.logger.error(f'Unreadable breakpoint metadata {metadata_path}: {exc}')
                metadata = None
            expiration = metadata.get('expiration_date') if isinstance(metadata , dict) else None
            if expiration is None or float(expiration) < now:
                cls._remove_tree(directory)
        horizon = now - cls.survival_time * 3600
        for feather in list(root.rglob('bkpt.*.feather')):
            directory = feather.parent
            if not directory.exists() or (directory / 'metadata.json').exists():
                continue
            mtimes = [path.stat().st_mtime for path in directory.iterdir() if path.is_file()]
            if mtimes and max(mtimes) < horizon:
                cls._remove_tree(directory)
        cls._prune_empty(root)

    def init_metadata(self):
        create_time = CALENDAR.now().timestamp()
        metadata = {
            'create_time' : create_time,
            'expiration_date' : create_time + self.survival_time * 3600,
        }
        self.write_metadata(metadata , overwrite = False)

    def save_breakpoint(self , datas : dict[Any , pd.DataFrame] , next_offset : int):
        if not self.breakpoint:
            return
        self.init_path()
        if not self.metadata_path.exists():
            self.init_metadata()
        keep_names = {f'bkpt.{offset}.feather' for offset in datas}
        for path in self.breakpoint_path.glob('bkpt.*.feather'):
            if path.name not in keep_names:
                path.unlink()
        for offset , df in datas.items():
            # The vendor page offset is recorded in the filename and cursor.
            Save.df(df.reset_index(drop=True), self.breakpoint_path.joinpath(f'bkpt.{offset}.feather'), vb_level='never')
        metadata = {
            'save_time' : CALENDAR.now().timestamp(),
            'next_offset' : next_offset,
            'paging': [2, self.limit, self.overlap],
            'resume_identity': self.resume_identity,
            'breakpoints' : list(datas.keys()),
        }
        self.append_metadata(metadata)
        self.logger.success(f'Saved {self} to {self.breakpoint_path}')

    def load_breakpoint(self) -> tuple[int , dict[int , pd.DataFrame]]:
        """return the offset and data of the breakpoint"""
        if not self.breakpoint:
            return 0 , {}
        self.sweep_expired(self.cache_root)
        self.init_path()
        metadata = self.load_metadata()
        if not metadata:
            self.init_metadata()
            return 0 , {}
        if 'next_offset' not in metadata:
            return 0, {}
        try:
            if metadata.get('paging') != [2, self.limit, self.overlap]:
                raise ValueError('legacy or incompatible paging strategy')
            if metadata.get('resume_identity') != self.resume_identity:
                raise ValueError('destination changed since the cached download began')
            dfs: dict[int, pd.DataFrame] = {}
            next_offset = 0
            for key in metadata['breakpoints']:
                offset = int(key)
                if offset != next_offset or offset in dfs:
                    raise ValueError('non-contiguous cached pages')
                page = Load.df(self.breakpoint_path / f'bkpt.{offset}.feather', key_column=None)
                if page.empty or (dfs and len(page) <= self.overlap):
                    raise ValueError('empty cached page')
                self._check(page, dfs, offset)
                dfs[offset] = page
                next_offset = offset + len(page) - self.overlap
            return next_offset, dfs
        except Exception as exc:
            self.logger.warning(f'{self} restarting incomplete query: {exc}')
            self.remove_path()
            return 0, {}

    def _check(self, page: pd.DataFrame, pages: dict[int, pd.DataFrame], offset: int):
        if not len(page.columns) or not page.columns.is_unique:
            raise _InvalidResponse(f'{self}: no columns or duplicate columns at offset={offset}')
        if self.validate_page:
            self.validate_page(page)
        if not pages:
            return
        previous = pages[next(reversed(pages))]
        if not page.columns.equals(previous.columns):
            raise ValueError(f'{self}: inconsistent page columns at offset={offset}')
        if self.overlap:
            left = previous.tail(1).reset_index(drop=True).astype(object)
            right = page.head(1).reset_index(drop=True).astype(object)
            try:
                pd.testing.assert_frame_equal(left.where(left.notna(), None),
                                              right.where(right.notna(), None), check_exact=True)
            except AssertionError as exc:
                raise ValueError(f'{self}: unstable or ignored offset={offset}') from exc

    def _request(self, offset: int, size: int) -> pd.DataFrame:
        if self.checkpoint:
            self.checkpoint()
        label = (f'Tushare OFFSET LIMIT: {self.fetcher_name}/{self.api_name} {self.kwargs} '
                 f'offset={offset}, limit={size}. Adjust query partitions (请调整查询分片)')
        if self.max_offset is not None and offset > self.max_offset:
            raise TushareOffsetError(f'{label} (max offset={self.max_offset})')
        call = self.tushare_api if self.already_locked else TS.locked(self.tushare_api)

        def request():
            try:
                return call(**self.kwargs, offset=offset, limit=size)
            except Exception as exc:
                if 'offset' in str(exc).lower():
                    return TushareOffsetError(f'{label}: {exc}')
                raise

        result = retry_call(request)
        if isinstance(result, TushareOffsetError):
            raise result
        if not isinstance(result, pd.DataFrame):
            raise TypeError(f'{self}: expected DataFrame at offset={offset}')
        return result

    def probe(self, offset: int) -> pd.DataFrame:
        """Read a validation sample without advancing the resume cursor."""
        page = self._request(offset, self.limit)
        self._check(page, {}, offset)
        return page

    @staticmethod
    def _digest(page: pd.DataFrame):
        return sha256(pd.util.hash_pandas_object(page, index=False).to_numpy().tobytes()).digest()

    @staticmethod
    def _concat_pages(frames: list[pd.DataFrame]) -> pd.DataFrame:
        """Keep floating fields numeric when a page contains only nulls for that field."""
        if len(frames) == 1:
            return frames[0].reset_index(drop=True)
        empty_columns = [frame.isna().all() for frame in frames]
        empty_fields = set().union(*(empty.index[empty] for empty in empty_columns))
        float_dtypes: dict[str, np.dtype] = {}
        for field in empty_fields:
            observed = [frame[field].dtype for frame, empty in zip(frames, empty_columns) if not empty[field]]
            if observed and all(isinstance(dtype, np.dtype) and dtype.kind in 'iuf' for dtype in observed):
                dtype = np.result_type(*observed)
                if dtype.kind == 'f':
                    float_dtypes[field] = dtype
        for i, (frame, empty) in enumerate(zip(frames, empty_columns)):
            replacements = {field: dtype for field, dtype in float_dtypes.items()
                            if empty[field] and frame[field].dtype != dtype}
            if replacements:
                frames[i] = frame.copy(deep=False)
                for field, dtype in replacements.items():
                    frames[i][field] = np.full(len(frame), np.nan, dtype=dtype)
        return pd.concat(frames, ignore_index=True)

    def fetch(self) -> pd.DataFrame:
        """Keep raw pages for boundary validation and remove only verified overlaps."""
        offset, pages = self.load_breakpoint()
        seen = {self._digest(frame) for frame in pages.values()}
        fetched = 0
        try:
            while True:
                if self.max_fetch_times > 0 and fetched >= self.max_fetch_times:
                    raise IterateFetchPageLimit(f'{self} hit {self.max_fetch_times} pages')
                if len(pages) >= 20000:
                    raise ValueError(f'{self}: excessive page count, check query partitions')
                page = self._request(offset, self.limit)
                self._check(page, pages, offset)
                if page.empty:
                    break
                if pages and self.overlap and len(page) == 1:
                    end = self._request(offset + 1, 1)
                    if len(end) or not end.columns.equals(page.columns):
                        raise ValueError(f'{self}: unconfirmed end of data at offset={offset + 1}')
                    break
                fingerprint = self._digest(page)
                if fingerprint in seen:
                    raise ValueError(f'{self}: repeated page at offset={offset}')
                seen.add(fingerprint)
                pages[offset] = page
                offset += len(page) - self.overlap
                fetched += 1
        except _InvalidResponse:
            if pages:
                self.save_breakpoint(pages, offset)
            raise
        except (ValueError, TypeError):
            # An invalid boundary cannot be fixed by replaying the same stale prefix.
            self.remove_path()
            raise
        except Exception:
            if pages:
                self.save_breakpoint(pages, offset)
            raise
        self.remove_path()
        if not pages:
            return page
        return self._concat_pages([frame.iloc[self.overlap if i else 0:] for i, frame in enumerate(pages.values())])


class TushareFetcher(Base.BoundLogger , metaclass=TushareFetcherMeta):
    """base class of TushareFetcher"""
    START_DATE  : int = 19970101
    DB_TYPE     : TushareDbTarget = ''
    UPDATE_FREQ : Base.lit.FreqUpdate | Any = None
    DB_SRC      : str = ''
    DB_KEY      : str = ''
    SKIP_ON_MACHINES : tuple[str , ...] = ()
    
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}Fetcher(type={self.DB_TYPE},db={self.DB_SRC}/{self.DB_KEY},start={self.START_DATE},freq={self.UPDATE_FREQ})'
    
    def __str__(self) -> str:
        if self.__class__.__name__.lower().endswith('fetcher'):
            name = self.__class__.__name__
        else:
            name = self.__class__.__name__ + 'Fetcher'
        return f'{name}()'

    @classmethod
    def load_tasks(cls):
        task_path = Path(__file__).parent.with_name('task')
        for path in sorted(task_path.rglob('*.py')):
            module_name = '.'.join(PATH.relative(path).with_suffix('').parts)
            import_module(module_name)

    @abstractmethod
    def get_data(self , date : int | Any = None , date2 : int | Any = None) -> pd.DataFrame: 
        """get required dataframe on given date""" 

    @abstractmethod
    def target_dates(self) -> Dates: 
        """get update dates"""

    def _info_fetcher_update_date(self) -> Dates:
        """update date for info fetcher"""
        assert self.UPDATE_FREQ , f'{self.__class__.__name__} UPDATE_FREQ must be set'
        update_to = CALENDAR.update_to(key = 'tushare')
        return Dates(update_to) if self.updatable(self.last_date() , self.UPDATE_FREQ , update_to) else Dates()

    def _date_fetcher_update_dates(self) -> Dates:
        """update dates for date fetcher"""
        assert self.UPDATE_FREQ , f'{self.__class__.__name__} UPDATE_FREQ must be set'
        return TS.dates_to_update(self.last_date() , self.UPDATE_FREQ) 
    
    def _fina_fetcher_update_dates(self , data_freq : Base.lit.FreqFinData = 'q' , consider_future : bool = False,
                                   *, check_mtime: bool = True) -> Dates:
        """update dates for fina fetcher"""
        assert self.UPDATE_FREQ , f'{self.__class__.__name__} UPDATE_FREQ must be set'
        update_to = CALENDAR.update_to(key = 'tushare')
        if check_mtime and not self.updatable(self.last_update_date(), self.UPDATE_FREQ, update_to):
            return Dates()

        dates = CALENDAR.qe_trailing(update_to , n_past = 3 , n_future = 4 if consider_future else 0 , another_date = self.last_date())
        if data_freq == 'y': 
            dates = [date for date in dates if date % 10000 == 1231]
        elif data_freq == 'h': 
            dates = [date for date in dates if date % 10000 in [630,1231]]

        return Dates(dates)

    @property
    def api(self):
        """get tushare pro api"""
        return TS.api

    @property
    def db_by_name(self) -> bool:
        """whether to use date type for the database"""
        return self.DB_TYPE in ['info' , 'time_series']
    
    def target_path(self , date : int | Any = None) -> Path:
        """get target path in database for date"""
        if self.db_by_name:  
            date = None
        else: 
            assert date is not None , f'{self.__class__.__name__} use date type but date is None'
        return DB.path(self.DB_SRC , self.DB_KEY , date)

    def set_rollback_date(self , rollback_date : int | None = None) -> None:
        """set rollback date to the fetcher for update rollback"""
        CALENDAR.check_rollback_date(rollback_date)
        assert not hasattr(self , '_rollback_date') , f'{self.__class__.__name__} rollback_date has been set'
        self._rollback_date = rollback_date

    @property
    def rollback_date(self) -> int | None:
        """get rollback date of the fetcher"""
        return getattr(self , '_rollback_date' , None)

    def last_date(self) -> int:
        """last date that has data of the database"""
        if self.db_by_name:
            ldate = PATH.file_modified_date(self.target_path() , self.START_DATE)
        else:
            dates = self.stored_dates()
            ldate = max(dates) if len(dates) else self.START_DATE
        if self.rollback_date: 
            ldate = min(ldate , self.rollback_date)
        return ldate

    @staticmethod
    def updatable(last_date : int , freq : Base.lit.FreqUpdate , update_to : int | None = None) -> bool:
        """check if the date is updatable given last date and frequency"""
        return TS.updatable(last_date , freq , update_to)
    
    def last_update_date(self) -> int:
        """last modified / updated date of the database"""
        if self.db_by_name:
            ldate = PATH.file_modified_date(self.target_path() , self.START_DATE)
        else:
            ldate = PATH.file_modified_date(self.target_path(self.last_date()) , self.START_DATE)
        if self.rollback_date: 
            ldate = min(ldate , self.rollback_date)
        return ldate

    def set_overwrite_range(self , overwrite : bool , start : int | None , end : int | None) -> None:
        """Enable forced re-download for ``[start, end]`` when ``overwrite`` is True."""
        self._overwrite = bool(overwrite)
        self._overwrite_start = start
        self._overwrite_end = end

    @property
    def overwrite(self) -> bool:
        return bool(getattr(self , '_overwrite' , False))

    def overwrite_target_dates(self) -> Dates:
        """Target dates for forced re-download within an explicit calendar range."""
        assert self._overwrite_start is not None and self._overwrite_end is not None , \
            'overwrite start/end are required'
        start , end = CALENDAR.update_schedule(self._overwrite_start , self._overwrite_end , key = 'tushare')
        if self.db_by_name:
            return Dates(end)
        if self.DB_TYPE == 'rolling':
            sep = int(getattr(self , 'ROLLING_SEP_DAYS' , 50))
            d , dates = start , [start]
            while d < end:
                d = CALENDAR.cd(d , sep)
                dates.append(min(d , end))
            return Dates(dates)
        if self.DB_TYPE == 'fina':
            data_freq = getattr(self , 'DATA_FREQ' , 'q')
            consider_future = bool(getattr(self , 'CONSIDER_FUTURE' , False))
            dates = CALENDAR.qe_trailing(
                end , n_past = 20 , n_future = 4 if consider_future else 0 , another_date = start)
            if data_freq == 'y':
                dates = [date for date in dates if date % 10000 == 1231]
            elif data_freq == 'h':
                dates = [date for date in dates if date % 10000 in [630 , 1231]]
            return Dates([date for date in dates if start <= date <= end])
        assert self.UPDATE_FREQ , f'{self.__class__.__name__} UPDATE_FREQ must be set'
        if self.UPDATE_FREQ == 'd':
            return Dates(start , end)
        return TS.dates_to_update(CALENDAR.td(start , -1).td , self.UPDATE_FREQ , end)

    @classmethod
    def update(
        cls , * , rollback_date : int | None = None ,
        overwrite : bool = False , start : int | None = None , end : int | None = None ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ) -> Base.UpdateFlag:
        """update the fetcher"""
        try:
            if MACHINE.name in cls.SKIP_ON_MACHINES:
                cls.logger.skipping(f'{cls.__name__} is skipped on {MACHINE.name}' , idt = 1 , add_prefix = True)
                return Base.UpdateFlag.SKIPPED
            fetcher = cls(indent = indent , vb_level = vb_level)
            fetcher.set_rollback_date(rollback_date)
            fetcher.set_overwrite_range(overwrite , start , end)

            flags = Base.UpdateFlagList()
            flags += fetcher.update_with_retries()
            if not overwrite:
                flags += fetcher.update_missing()
            return flags.summarize()
        except (RequestTimeout, TimeoutError) as e:
            cls.logger.error(f'Download failed (timeout): {type(e).__name__}: {e}')
            return Base.UpdateFlag.FAILED
        except Exception as e:
            cls.logger.error(f'Update failed: {e}' if rollback_date is None else f'Update rollback failed: {e}')
            cls.logger.print_exc(e)
            return Base.UpdateFlag.FAILED

    def check_server_down(self) -> bool:
        """check if the tushare server is down"""
        if TS.server_down:
            self.logger.only_once(
                f'Will not update because Tushare server is down' , 
                object = self , mark = 'tushare_server_down' , printer = 'error')
            return True
        return False

    def update_dates(self , dates : Base.intDates , **kwargs) -> Dates:
        """update the fetcher given dates"""
        dates = Dates(dates)
        if self.check_server_down(): 
            return dates
        for date in dates: 
            DB.save(self.get_data(date) , self.DB_SRC , self.DB_KEY , date = date , indent = self.indent + 1 , vb_level = self.vb_level + 1)
        return dates

    def update_with_retries(self , timeout_wait_seconds = 20 , timeout_max_retries = 10) -> Base.UpdateFlag:
        """update the fetcher with retries"""
        dates = self.overwrite_target_dates() if self.overwrite else self.target_dates()

        if dates.empty: 
            self.logger.skipping(f'Already fetched up to {CALENDAR.update_to(key = 'tushare')}!')
            return Base.UpdateFlag.SKIPPED

        updated_dates = np.array([], dtype = int)
        
        while timeout_max_retries >= 0:
            try:
                new_dates = self.update_dates(dates)
                updated_dates = np.concatenate([updated_dates , new_dates])
            except (RequestTimeout, TimeoutError, TushareOffsetError):
                # Preserve the exception type for the dedicated failure handler.
                raise
            except Exception as e:
                if '最多访问' in str(e):
                    if timeout_max_retries <= 0: 
                        self.logger.warning(f'max retries reached: {e}')
                    else:
                        self.logger.alert1(f'{e} , wait {timeout_wait_seconds} seconds' , idt = 1)
                        time.sleep(timeout_wait_seconds)
                elif 'Connection to api.waditu.com timed out' in str(e):
                    self.logger.error(e)
                    TS.server_down = True
                    self.check_server_down()
                    raise Exception('Tushare server is down, skip update')
                else: 
                    raise e
            else:
                break
            timeout_max_retries -= 1
            dates = self.target_dates()
        if not len(updated_dates):
            self.logger.skipping('No new data published')
            return Base.UpdateFlag.SKIPPED
        self.logger.success(f'Fetched for {Dates(updated_dates)}' , add_prefix = True)
        return Base.UpdateFlag.SUCCESS

    def locked_fetch(self , tushare_api : Callable[..., T] , *args, **kwargs) -> pd.DataFrame:
        """fetch from tushare with threading lock"""
        with TS.lock:
            ret = tushare_api(*args, **kwargs)
        if not isinstance(ret , pd.DataFrame):
            raise TypeError(f'{self} must return a pd.DataFrame, but got {ret}')
        if len(ret.columns) == 0:
            raise ValueError(f'{self}: Tushare returned no columns; download failed')
        return ret

    def iterate_fetch(self , tushare_api : Callable[..., T] , limit = 2000 , max_fetch_times = -1 , breakpoint : bool = False , **kwargs) -> pd.DataFrame:
        """iterate fetch from tushare with threading lock (defined in TushareIterateFetcher)"""
        iterate_fetcher = TushareIterateFetcher(self.__class__.__name__ , tushare_api , limit , max_fetch_times = max_fetch_times , breakpoint = breakpoint , **kwargs)
        return iterate_fetcher.fetch()
        
    def missing_dates(self , **kwargs) -> Dates:
        """get missing dates"""
        return Dates()

    def stored_dates(self) -> Dates:
        """get stored dates"""
        return DB.dates(self.DB_SRC , self.DB_KEY)

    @classmethod
    def update_missing(cls) -> Base.UpdateFlag:
        """update missing dates"""
        fetcher = cls()
        missing_dates = fetcher.missing_dates()
        if missing_dates.empty:
            return Base.UpdateFlag.SKIPPED
        fetcher.update_dates(missing_dates , step = 1)
        return Base.UpdateFlag.SUCCESS
        
class InfoFetcher(TushareFetcher):
    """base class of info fetcher , implement get_data for real use"""
    DB_TYPE = 'info'
    UPDATE_FREQ = 'd'
    DB_SRC = 'information'

    def target_dates(self) -> Dates:
        return self._info_fetcher_update_date()

class TimeSeriesFetcher(TushareFetcher):
    """base class of time series fetcher , implement get_data for real use"""
    DB_TYPE = 'time_series'
    UPDATE_FREQ = 'd'

    def target_dates(self) -> Dates:
        return self._info_fetcher_update_date()

class TradeDataFetcher(TushareFetcher):
    """base class of date fetcher , implement get_data for real use"""
    DB_TYPE = 'date'
    DB_SRC = 'trade'

    def target_dates(self) -> Dates: 
        return self._date_fetcher_update_dates()

class DayFetcher(TradeDataFetcher):
    """base class of day fetcher , implement get_data for real use"""
    UPDATE_FREQ = 'd'

    def missing_dates(self , updated = True , **kwargs) -> Dates:
        """get missing dates"""
        start , end = CALENDAR.update_schedule(self.START_DATE , None , key = 'tushare')
        dates = Dates(start , end).diff(self.stored_dates())
        return dates.diff(self.stored_dates())

    def target_dates(self) -> Dates:
        """get target dates"""
        return self._date_fetcher_update_dates().intersect(self.missing_dates())

class WeekFetcher(TradeDataFetcher):
    """base class of week fetcher , implement get_data for real use"""
    UPDATE_FREQ = 'w'

class MonthFetcher(TradeDataFetcher):
    """base class of month fetcher , implement get_data for real use"""
    UPDATE_FREQ = 'm'

class FinaFetcher(TushareFetcher):
    """base class of fina fetcher , implement get_data for real use"""
    DB_TYPE = 'fina'
    UPDATE_FREQ = 'd'
    DB_SRC = 'financial'
    DATA_FREQ : Base.lit.FreqFinData = 'q'
    CONSIDER_FUTURE = False

    def target_dates(self) -> Dates:
        return self._fina_fetcher_update_dates(self.DATA_FREQ , self.CONSIDER_FUTURE)

class RollingFetcher(TushareFetcher):
    """base class of rolling fetcher , implement get_data for real use"""
    DB_TYPE = 'rolling'
    UPDATE_FREQ = 'd'

    ROLLING_BACK_DAYS = 30
    ROLLING_SEP_DAYS = 50
    ROLLING_DATE_COL = 'date'
    SAVEING_DATE_COL = True

    def __init__(self , *args , **kwargs):
        super().__init__(*args , **kwargs)
        assert self.ROLLING_BACK_DAYS > 0 , f'{self.__class__.__name__} ROLLING_BACK_DAYS must be positive'
        assert self.ROLLING_SEP_DAYS > 0 , f'{self.__class__.__name__} ROLLING_BACK_DAYS must be positive'

    def target_dates(self) -> Dates:
        """get update dates for rolling fetcher"""
        assert self.UPDATE_FREQ , f'{self.__class__.__name__} UPDATE_FREQ must be set'
        update_to = CALENDAR.update_to(key = 'tushare')
        update = self.updatable(self.last_update_date() , self.UPDATE_FREQ , update_to)
        if not update: 
            return Dates()

        rolling_last_date = max(self.START_DATE , CALENDAR.cd(self.last_date() , -self.ROLLING_BACK_DAYS))
        update_dates = TS.dates_to_update(rolling_last_date , self.UPDATE_FREQ , update_to)
        d , dates = update_dates[0] , [update_dates[0]]
        while True:
            d = CALENDAR.cd(d , self.ROLLING_SEP_DAYS)
            dates.append(min(d , update_to))
            if d >= update_to: 
                break
        return Dates(dates)

    def update_dates(self , dates : Dates) -> Dates:
        """override TushareFetcher.update_with_dates because rolling fetcher needs get data by ROLLING_SEP_DAYS intervals"""
        assert self.DB_TYPE == 'rolling' , f'{self.__class__.__name__} is not a rolling fetcher'
        updated_dates = []
        for i in range(len(dates) - 1):
            start , end = CALENDAR.cd(dates[i] , 1) , dates[i+1]
            df = self.get_data(start , end)
            if df.empty: 
                continue
            assert self.ROLLING_DATE_COL in df.columns , f'{self.ROLLING_DATE_COL} not in {df.columns}'
            for date in df[self.ROLLING_DATE_COL].unique():
                subdf = df.query(f'{self.ROLLING_DATE_COL} == @date').reset_index(drop=True)
                if not self.SAVEING_DATE_COL: 
                    subdf = subdf.drop(columns = [self.ROLLING_DATE_COL])
                DB.save(subdf , self.DB_SRC , self.DB_KEY , date = date , indent = self.indent + 1 , vb_level = self.vb_level + 1)
                updated_dates.append(date)
        return Dates(updated_dates)
