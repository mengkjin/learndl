"""Read and publish serialized DataBlocks and manage the raw quote cache."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args

import numpy as np
import pandas as pd
import polars as pl
import torch

from src.proj import Base, DB, Dates, Load, Save
from src.proj.db.basic.const import canonical_db_source
from src.proj.db.io.dataframe import dfIOHandler
from src.proj.db.io.snapshot import snapshot_read_path

if TYPE_CHECKING:
    from .data_block import DataBlock

__all__ = ['DumpSuffix', 'FREQUENT_DBS', 'exposure_versions', 'fill_trade_cache', 'load_dict', 'load_dump', 'load_raw',
           'preprocess_dates', 'raw_sources_only', 'save_dict', 'save_dump']

DumpSuffix: TypeAlias = Literal['.mmap', '.pt', '.feather']
# Rollback also invalidates legacy CNE5 dumps, even though readers now bypass them.
_CNE5_EXPOSURE = 'models.tushare_cne5_exp'
FREQUENT_DBS = ('trade.day', 'trade.day_val', _CNE5_EXPOSURE)
_raw_sources: ContextVar[bool] = ContextVar('datablock_raw_sources', default=False)


@contextmanager
def raw_sources_only():
    """Read current database files without loading or republishing raw block caches."""
    token = _raw_sources.set(True)
    try:
        yield
    finally:
        _raw_sources.reset(token)


def save_dict(data : dict , file_path : Base.strPath) -> None:
    """
    Save a dictionary to disk.

    Supports ``.npz`` (numpy compressed) and ``.pt`` / ``.pth`` (torch pickle)
    formats, chosen by the file suffix.
    """
    file_path = Path(file_path)
    assert not file_path.exists() or file_path.is_file() , file_path
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    if file_path.suffix in ['.npz' , '.npy' , '.np']:
        np.savez_compressed(file_path , **data)
    elif file_path.suffix in ['.pt' , '.pth']:
        torch.save(data , file_path , pickle_protocol = 5)
    else:
        raise Exception(file_path)


def load_dict(file_path : Base.strPath , keys = None) -> dict[str,Any]:
    """
    Load a dictionary from disk.

    Supports ``.npz`` and ``.pt`` / ``.pth`` formats.  If ``keys`` is given,
    only those keys are returned (intersected with the file's actual keys).
    The file must exist; an ``AssertionError`` is raised otherwise.
    """
    file_path = Path(file_path)
    assert file_path.exists() and file_path.is_file() , file_path
    if file_path.suffix in ['.npz' , '.npy' , '.np']:
        file = np.load(file_path)
    elif file_path.suffix in ['.pt' , '.pth']:
        file = Load.torch(file_path)
    else:
        raise Exception(file_path)
    keys = file.keys() if keys is None else np.intersect1d(keys , list(file.keys()))
    data = {k:file[k] for k in keys}
    return data


def exposure_versions(db_src: str, db_key: str, dates: Dates, use_alt: bool) -> dict[int, tuple[int, ...] | None]:
    """Track requested CNE5 partitions for a process-local block, including absent dates."""
    if f'{canonical_db_source(db_src)}.{db_key}' != _CNE5_EXPOSURE:
        return {}
    table = DB.DBPath(db_src, db_key)
    versions: dict[int, tuple[int, ...] | None] = {}
    for day in dates:
        path = table.existing_path(day, use_alt=use_alt)
        versions[day] = None
        if path is None:
            continue
        # Fingerprint the same copy that the DB reader sees in a read snapshot.
        source = Path(snapshot_read_path(path))
        if source.is_file():
            stat = source.stat()
            versions[day] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return versions


def fill_trade_cache(df: pd.DataFrame | pl.DataFrame, db_src: str, db_key: str) -> None:
    """Reuse bulk-loaded quotes in the process-local trading cache."""
    source = canonical_db_source(db_src)
    if source == 'trade' and len(df):
        from src.data.loader.data_vendor import DATAVENDOR

        DATAVENDOR.db_loads_callback(df, source, db_key)


def preprocess_dates(cls: type[DataBlock], key: str, frame: Base.lit.DataBlockTimeFrame) -> np.ndarray:
    """Read the date index without loading mmap values."""
    path = cls.path_preprocess(key, frame)
    if not path.exists():
        return np.array([], dtype=int)
    if path.suffix == '.mmap':
        return np.asarray(Load.mmap(path, values=False, index=True)['index']['date'])
    if path.suffix == '.feather':
        return pl.read_ipc(path, columns=['date']).get_column('date').unique().to_numpy()
    return np.asarray(load_dict(path)['date'])


def load_raw(
    cls: type[DataBlock], db_src : str , db_key : str , start = None , end = None , * ,
    dates : Base.alias.DateType = None , feature : Base.alias.NamesType = None , cache_min_dates: int, use_alt = True , vb_level : Base.lit.VerbosityLevel = 'max'
) -> DataBlock:
    """
    Load a block from the database, with smart caching for frequent DB keys.

    Date-only caches cannot prove freshness after historical changes to
    adjustment factors or CNE5. Read these inputs through DB.
    """
    dates = Dates(dates , start , end)
    db_src = canonical_db_source(db_src)
    source = f'{db_src}.{db_key}'
    current_factors = source == 'trade.day' and (
        feature is None or 'adjfactor' in Base.ensure_name_list(feature, [])
    )
    if _raw_sources.get() or source == _CNE5_EXPOSURE or current_factors:
        block = cls.load_from_db(db_src, db_key, dates=dates, use_alt=use_alt, vb_level=vb_level)
        if current_factors and not block.empty and 'adjfactor' not in block.feature:
            raise ValueError('Missing adjfactor column in trade.day')
        return block.align(date=dates.dates, feature=feature, inplace=True)
    if source in FREQUENT_DBS:
        if dates.size >= cache_min_dates:
            block = cls.load_dump(category = 'raw' , db_src = db_src , db_key = db_key)
            loaded = True
        else:
            block = cls()
            loaded = False
        saved_dates = block.date if block.date is not None else np.array([])
        update_dates = dates.diff(saved_dates , inplace = False)
        if update_dates:
            new_block = cls.load_from_db(db_src , db_key , dates = update_dates , use_alt = use_alt , vb_level = vb_level) # no feature selection here
            block = block.merge_others(new_block , inplace = True)
        if (update_dates and loaded) or not cls.path_raw(db_src , db_key).exists():
            # A cold cache or a merge with new features can lose the raw flags.
            # The block still contains all source columns until the alignment below.
            block.set_flags(category = 'raw' , db_src = db_src , db_key = db_key).save_dump()
        block = block.align(date = dates.dates , feature = feature , inplace = True)
    else:
        block = cls.load_from_db(db_src , db_key , dates = dates , feature = feature , use_alt = use_alt , vb_level = vb_level)
    return block


def load_dump(cls: type[DataBlock], **kwargs) -> DataBlock:
    """
    Load a block from a pre-saved dump file.

    The ``flags`` kwargs determine which path to read from:
    - ``category='preprocess'``: reads from the preprocessed dump path
    - ``category='raw'``: reads from the raw cached dump path

    Supports ``.mmap`` (memory-mapped), ``.pt`` (torch pickle), and
    ``.feather`` formats.  Returns an empty block if no file is found.
    """
    flags = kwargs
    if flags.get('category') == 'preprocess':
        path = cls.path_preprocess(flags['preprocess_key'] , flags.get('frame' , flags.get('type' , 'fit')))
    else:
        path = cls.path_raw(flags['db_src'] , flags['db_key'])

    if not path.exists():
        for suffix in get_args(DumpSuffix):
            path = path.with_suffix(suffix)
            if path.exists():
                break

    if path.exists():
        if path.suffix == '.mmap':
            assert path.is_dir() , path
            data = Load.mmap(path , values=True , index=True)
            block = cls(data['values'] , data['index']['secid'] , data['index']['date'] , data['index']['feature'])
        elif path.suffix == '.pt':
            block = cls(**load_dict(path))
        elif path.suffix == '.feather':
            block = cls.from_pandas(pd.read_feather(path))
        else:
            raise ValueError(f'Unsupported suffix: {path.suffix}')
    else:
        block = cls()
    return block.set_flags(**flags)


def save_dump(block: DataBlock) -> None:
    """
    save the block to PATH.block
    """
    if block.empty:
        return
    flags = block.flags
    if flags.get('category') == 'raw':
        assert not block.price_adjusted and not block.volume_adjusted , f'price and volume must not be adjusted before saving!'
        db_src = canonical_db_source(flags['db_src'])
        db_key = flags['db_key']
        assert f'{db_src}.{db_key}' in FREQUENT_DBS, f'{db_src}.{db_key} is not a frequent db!'
        path = block.path_raw(db_src, db_key)
    elif flags.get('category') == 'preprocess':
        path = block.path_preprocess(flags['preprocess_key'] , flags.get('frame' , flags.get('type' , 'fit')))
        key = flags['preprocess_key'].lower()
        if key.startswith('y_'):
            # Legacy fallback is read-only: new writes always use Y_*.
            path = path.with_name(f'Y_{key[2:]}{path.suffix}')
    else:
        raise ValueError(f'Unsupported category: {flags.get("category")} , please set correct category before saving!')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.feather':
        assert not path.exists() or path.is_file() , path
        dfIOHandler.save_df(block.to_dataframe(), path)
    elif path.suffix == '.mmap':
        assert not path.exists() or path.is_dir() , path
        path.mkdir(parents=True, exist_ok=True)
        Save.mmap(block.values , path , index = {'date' : block.date , 'secid' : block.secid , 'feature' : block.feature})
    elif path.suffix == '.pt':
        assert not path.exists() or path.is_file() , path
        save_dict({'values' : block.values , 'date' : block.date.astype(int) , 'secid' : block.secid.astype(int) , 'feature' : block.feature} , path)
    else:
        raise ValueError(f'Unsupported suffix: {path.suffix}')
