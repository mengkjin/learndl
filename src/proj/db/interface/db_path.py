"""Structure of database path."""
from __future__ import annotations

import numpy as np

from pathlib import Path
from collections.abc import Generator

from src.proj.core import intDatesNone , lit
from src.proj.env import PATH
from src.proj.log import Logger
from src.proj.cal import Dates
from src.shared.partition_dates import partition_date

from src.proj.db.basic import (
    DF_SUFFIX , SRC_ALTERNATIVES , DB_BY_NAME , DB_BY_DATE , EXPORT_BY_NAME , EXPORT_BY_DATE ,
    LEGACY_DB_SOURCES, canonical_db_source, flat_dates
)

__all__ = [
    'DBPath' , 'rename' , 'path' , 'dates' , 'paths' , 'min_date' , 'max_date'
]

_MIN_DATE_CACHE : dict[str , int] = {}
_MAX_DATE_CACHE : dict[str , int] = {}
_LEGACY_DIRECTORY_NAMES = {source: legacy for legacy, source in LEGACY_DB_SOURCES.items()}

class DBPath:
    """DB Path structure of db_src and db_key"""
    src_alternatives = SRC_ALTERNATIVES
    db_by_name = DB_BY_NAME
    db_by_date = DB_BY_DATE
    export_by_name = EXPORT_BY_NAME
    export_by_date = EXPORT_BY_DATE

    instance_cache : dict[str , DBPath] = {}

    def __new__(cls , db_src : str , db_key : str):
        db_src = canonical_db_source(db_src)
        if f'{db_src}/{db_key}' not in cls.instance_cache:
            cls.instance_cache[f'{db_src}/{db_key}'] = super().__new__(cls)
        return cls.instance_cache[f'{db_src}/{db_key}']

    def __init__(self , db_src : str , db_key : str):
        self.src = canonical_db_source(db_src)
        self.key = db_key

    def __repr__(self):
        return f'{self.src}/{self.key}'

    @classmethod
    def iter_srcs(cls) -> Generator[str, None, None]:
        """iterate over all database sources"""
        for db_src in cls.db_by_name + cls.db_by_date + cls.export_by_name + cls.export_by_date:
            yield db_src

    @classmethod
    def ByName(cls , db_src : str) -> bool:
        """whether the database is by name"""
        return canonical_db_source(db_src) in cls.db_by_name + cls.export_by_name

    @classmethod
    def ByDate(cls , db_src : str) -> bool:
        """whether the database is by date"""
        return canonical_db_source(db_src) in cls.db_by_date + cls.export_by_date

    @classmethod
    def Parent(cls , db_src : str , db_key : str | None = None) -> Path:
        """get database parent _db_path"""
        db_src = canonical_db_source(db_src)
        if db_src in cls.db_by_name + cls.db_by_date:
            parent = PATH.db / f'DB_{db_src}'
            legacy = _LEGACY_DIRECTORY_NAMES.get(db_src)
            if legacy is not None and not parent.exists() and not parent.is_symlink():
                previous = PATH.db / f'DB_{legacy}'
                # Older release patches and work admitted before this patch use the existing directory.
                if previous.is_dir() and not previous.is_symlink():
                    parent = previous
        elif db_src in ['pred' , 'factor']:
            parent = getattr(PATH , db_src)
        elif db_src in cls.export_by_name + cls.export_by_date:
            parent = PATH.export.joinpath(db_src)
        else:
            raise ValueError(f'{db_src} not in {cls.db_by_name} / {cls.db_by_date} / {cls.export_by_name} / {cls.export_by_date} / pred / factor')
        if db_key is None or db_src in cls.db_by_name + cls.export_by_name:
            return parent
        else:
            return parent.joinpath(db_key)

    @classmethod
    def PathExact(cls , db_src : str , db_key : str , date : int | None = None) -> Path:
        """get exact path of database"""
        db_path = cls(db_src, db_key)
        if db_path.by_name:
            return db_path.parent.joinpath(f'{db_key}.{DF_SUFFIX}')
        else:
            assert date is not None , f'{db_src} use date type but date is None'
            return db_path.parent.joinpath(str(int(date) // 10000) , f'{db_key}.{str(date)}.{DF_SUFFIX}')

    @property
    def parent(self) -> Path:
        """get database parent _db_path"""
        return self.Parent(self.src , self.key)

    @property
    def by_name(self) -> bool:
        """whether the database is by name"""
        return self.ByName(self.src)

    @property
    def by_date(self) -> bool:
        """whether the database is by date"""
        return self.ByDate(self.src)

    def syntax(self , date : intDatesNone = None) -> str:
        """get syntax of database"""
        if self.by_name:
            return f'{self.src}.{self.key}'
        else:
            return f'{self.src}.{self.key}.{Dates(date)}'

    def years(self) -> list[int]:
        """Get the years that contain at least one formal partition."""
        return [int(folder.name) for folder in self._year_folders() if len(self._year_dates(folder))]

    def _year_folders(self) -> list[Path]:
        directory = self.parent
        if self.by_name or self.key.startswith('.') or not directory.is_dir():
            return []
        return [folder for folder in directory.iterdir() if len(folder.name) == 4
                and folder.name.isascii() and folder.name.isdigit()
                and not folder.is_symlink() and folder.is_dir()]

    def _year_dates(self, directory: Path) -> Dates:
        return flat_dates(directory, prefix=f'{self.key}.', suffix=f'.{DF_SUFFIX}', year=int(directory.name))

    def dates(self , start = None , end = None , year = None , * , use_alt = False) -> Dates:
        """get dates from any database data"""
        if use_alt:
            candidates = [self] + self.alternatives()
            return sum((db_path.dates(start, end, year, use_alt=False) for db_path in candidates), Dates())
        if self.by_name or self.key.startswith('.'):
            return Dates()
        if year is not None:
            return self._year_dates(self.parent / f'{int(year):04d}').slice(start, end)
        first_year = int(start) // 10000 if start is not None else 1
        last_year = int(end) // 10000 if end is not None else 9999
        days = [day for folder in self._year_folders() if first_year <= int(folder.name) <= last_year
                for day in self._year_dates(folder)]
        return Dates(days).slice(start, end)
    
    def min_date(self , * , use_alt = False , cache = True) -> int:
        """get minimum date from any database data"""
        if use_alt:
            candidates = [self] + self.alternatives()
            return min(db_path.min_date(use_alt = False , cache = cache) for db_path in candidates)
        else:
            if cache and f'{self.src}/{self.key}' in _MIN_DATE_CACHE:
                return _MIN_DATE_CACHE[f'{self.src}/{self.key}']
            mdate = 99991231
            for folder in sorted(self._year_folders()):
                days = self._year_dates(folder)
                if len(days):
                    mdate = days.min
                    break
            _MIN_DATE_CACHE[f'{self.src}/{self.key}'] = mdate
            return mdate

    def max_date(self , * , use_alt = False , cache = True) -> int:
        """get maximum date from any database data"""
        if use_alt:
            candidates = [self] + self.alternatives()
            return max(db_path.max_date(use_alt = False , cache = cache) for db_path in candidates)
        else:
            if cache and f'{self.src}/{self.key}' in _MAX_DATE_CACHE:
                return _MAX_DATE_CACHE[f'{self.src}/{self.key}']
            mdate = 0
            for folder in sorted(self._year_folders(), reverse=True):
                days = self._year_dates(folder)
                if len(days):
                    mdate = days.max
                    break
            _MAX_DATE_CACHE[f'{self.src}/{self.key}'] = mdate
            return mdate

    def date_closest(self , date : int | None , * , within_years : int = 1) -> int | None:
        """get closest date from database"""
        if date is None:
            return None
        year = int(date) // 10000
        for minus_year in range(within_years + 1):
            dates = self.dates(end = date , year = year - minus_year)
            if len(dates) > 0:
                return max(dates)
        return None

    def get_paths(self , dates : intDatesNone = None , start : int | None = None , end : int | None = None , year = None , 
                  use_alt = False , closest = False) -> dict[int, Path]:
        """get paths from database"""
        if dates is None:
            assert start is not None or end is not None , f'start or end must be provided if dates is not provided'
            dates = self.dates(start, end, year, use_alt=use_alt)
        else:
            dates = Dates(dates)
        paths = {date: found for date in dates if (found := self.existing_path(date, use_alt=use_alt)) is not None}
        if closest and len(dates) > 0 and min(dates) not in paths:
            candidates = [self, *self.alternatives()] if use_alt else [self]
            available = [previous for candidate in candidates
                         if (previous := candidate.date_closest(min(dates))) is not None]
            if available:
                previous = max(available)
                if (path := self.existing_path(previous, use_alt=use_alt)) is not None:
                    paths[previous] = path
        return paths

    def alternatives(self) -> list[DBPath]:
        """get alternatives of database"""
        if self.src in self.src_alternatives:
            return [DBPath(alt_src , self.key) for alt_src in self.src_alternatives[self.src]]
        return []

    def path_exact(self , date = None) -> Path:
        """get exact path of database"""
        return self.PathExact(self.src , self.key , date)

    def _is_data_file(self, path: Path) -> bool:
        if path.name.startswith('.'):
            return False
        if self.by_name:
            return path.is_file()
        day = partition_date(path.name, prefix=f'{self.key}.', suffix=f'.{DF_SUFFIX}')
        return (day is not None and path.parent.name == str(day.year)
                and not path.parent.is_symlink() and not path.is_symlink() and path.is_file())

    def path_closest(self , date = None) -> Path:
        """get closest path of database"""
        if self.by_name:
            path = self.path_exact()
        else:
            assert date is not None , f'{self.src} use date type but date is None'
            date = self.date_closest(date) or date
            path = self.path_exact(date)
        return path

    def path(
        self , date : int | None = None , use_alt = False , closest = False , 
        indent = 1 , vb_level : lit.VerbosityLevel = 'max'
    ) -> Path:
        """
        Get path of database
        Parameters
        ----------
        db_src: str
            database source name , or factor or pred
        db_key: str
            database key , or factor name or pred name
        date: int, default None
            date to be saved, if the db is by date, date is required
        """
        return self.existing_path(date, use_alt=use_alt, closest=closest, indent=indent, vb_level=vb_level) or self.path_exact(date)

    def existing_path(
        self, date: int | None = None, *, use_alt=False, closest=False,
        indent=1, vb_level: lit.VerbosityLevel = 'max',
    ) -> Path | None:
        """Find a formal file for a read, including any requested fallbacks."""
        path = self.path_exact(date)
        if self._is_data_file(path):
            return path

        candidates = self.alternatives() if use_alt else []
        for db_path in candidates:
            if db_path._is_data_file(alt_path := db_path.path_exact(date)):
                Logger.stdout(f'{self} use alternative path: {alt_path}' , indent = indent , vb_level = vb_level , italic = True)
                return alt_path
            
        if closest:
            all_candidates = [self] + candidates
            closest_dates = [db_path.date_closest(date) or -1 for db_path in all_candidates]
            idx = np.argmax(closest_dates)
            if closest_dates[idx] >= 0:
                alt_path = all_candidates[idx].path_exact(closest_dates[idx])
                if all_candidates[idx]._is_data_file(alt_path):
                    Logger.stdout(f'{self} use closest path: {alt_path}' , indent = indent , vb_level = vb_level , italic = True)
                    return alt_path

        return None

    def rename(self , new_db_key : str):
        """rename database from db_key to new_db_key"""
        assert new_db_key not in PATH.list_files(self.parent.parent) , f'{new_db_key} already exists in {self.parent}'
        if self.by_name:
            old_path = self.path_exact()
            new_path = self.PathExact(self.src , new_db_key)
            old_path.rename(new_path)
        else:
            for date in self.dates():
                old_path = self.path_exact(date)
                new_path = self.PathExact(self.src , new_db_key , date)
                new_path.parent.mkdir(parents=True , exist_ok=True)
                old_path.rename(new_path)
            [d.rmdir() for d in self.parent.iterdir() if d.is_dir()]
            self.parent.rmdir()

    def clear_date_cache(self) -> None:
        """clear date cache due to writing data"""
        _MIN_DATE_CACHE.pop(f'{self.src}/{self.key}', None)
        _MAX_DATE_CACHE.pop(f'{self.src}/{self.key}', None)

def rename(db_src : str , db_key : str , new_db_key : str) -> None:
    """rename database from db_key to new_db_key"""
    return DBPath(db_src , db_key).rename(new_db_key)

def path(db_src : str , db_key : str , date : int | None = None , * , use_alt = False) -> Path:
    """Get path of database
    Parameters
    ----------
    db_src: str
        database source name , or export source name (etc. pred , factor , market_factor , factor_stats_daily , factor_stats_weekly)
    db_key: str
        database key , or export key name
    date: int, default None
        date to be saved, if the db is by date, date is required
    """
    return DBPath(db_src , db_key).path(date , use_alt = use_alt)

def dates(db_src : str , db_key : str , start : int | None = None , end : int | None = None , year = None , use_alt = False) -> Dates:
    """get dates from any database data"""
    dates = DBPath(db_src , db_key).dates(start , end , year , use_alt = use_alt)
    return dates

def paths(db_src : str , db_key : str , * , dates : intDatesNone = None , start : int | None = None , end : int | None = None , year = None , use_alt = False) -> list[Path]:
    """get paths from any database data"""
    db_path = DBPath(db_src , db_key)
    if db_path.by_name:
        return [db_path.path_exact()]
    else:
        return list(db_path.get_paths(dates, start, end, year, use_alt=use_alt).values())
    
def min_date(db_src : str , db_key : str , *, use_alt = False) -> int:
    """Get the minimum date from any database data."""
    return DBPath(db_src, db_key).min_date(use_alt=use_alt)

def max_date(db_src : str , db_key : str , *, use_alt = False) -> int:
    """Get the maximum date from any database data."""
    return DBPath(db_src, db_key).max_date(use_alt=use_alt)
