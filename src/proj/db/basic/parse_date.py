"""Extract date from path and directory."""
from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Mapping

from src.proj.core import strPath , strPaths
from src.proj.cal import Dates
from src.shared.partition_dates import partition_date

__all__ = ['path_date', 'file_dates', 'dir_dates', 'flat_dates', 'load_df_max_date', 'load_df_min_date']

def path_date(path : strPath) -> int:
    """get date from path"""
    return int(Path(path).stem[-8:])

def file_dates(paths : strPaths , startswith = '' , endswith = '') -> Dates:
    """Read legacy filename dates from explicitly supplied visible paths."""
    if isinstance(paths , Mapping):
        paths = paths.values()
    paths = [Path(p) for p in paths]
    dates = []
    for path in paths:
        if (any(part.startswith('.') for part in path.parts)
                or not path.name.startswith(startswith) or not path.name.endswith(endswith)):
            continue
        stem = path.stem
        prefix = stem[:-8]
        if prefix and not prefix.endswith(('.', '_', '-')):
            continue
        if day := partition_date(path.name, prefix=prefix, suffix=path.suffix):
            dates.append(day.year * 10000 + day.month * 100 + day.day)
    return Dates(dates)

def dir_dates(directory : Path , start = None , end = None , year = None) -> Dates:
    """Read legacy file dates relative to a directory."""
    paths = [path.relative_to(directory) for path in directory.rglob('*') if path.is_file()]
    dates = file_dates(paths)
    dates = dates.slice(start , end).filter(year)
    return dates

def flat_dates(directory: strPath, *, prefix: str, suffix: str, year: int | None = None) -> Dates:
    """Scan direct children with the caller's declared filename and optional year."""
    directory = Path(directory)
    dates = []
    if not directory.name.startswith('.') and not directory.is_symlink() and directory.is_dir():
        with os.scandir(directory) as entries:
            for entry in entries:
                day = partition_date(entry.name, prefix=prefix, suffix=suffix)
                if (day is not None and (year is None or day.year == year)
                        and entry.is_file(follow_symlinks=False)):
                    dates.append(day.year * 10000 + day.month * 100 + day.day)
    return Dates(dates)

def load_df_max_date(path : strPath) -> int:
    """load dataframe from path"""
    from src.proj.db.io.dataframe import load_df_max_date
    return load_df_max_date(path)

def load_df_min_date(path : strPath) -> int:
    """load dataframe from path"""
    from src.proj.db.io.dataframe import load_df_min_date
    return load_df_min_date(path)
