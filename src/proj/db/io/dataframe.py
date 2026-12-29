"""Load, save, and path helpers for versioned tables under ``PATH.data`` (feather/parquet, tar, parallel IO)."""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
from pyarrow import feather, parquet
import io
import os
from uuid import uuid4

from pathlib import Path
from typing import Any , Literal , TypeAlias , TYPE_CHECKING
from collections.abc import Mapping, Iterable, Callable

from src.proj.env import MACHINE
from src.proj.log import Logger
from src.proj.core import strPath , strPaths , lit
from src.proj.core.literals import PandasAccelerator , PolarsAccelerator

from src.proj.db.basic import DF_SUFFIX, TAR_SUFFIXES, path_date, dfHandler
from .output_lock import output_lock
from .snapshot import snapshot_read_path, snapshot_active
from .table_schema import frame_to_arrow, normalize_arrow, normalize_frame, validate_write_path

WriteMode : TypeAlias = Literal['a' , 'w']
if TYPE_CHECKING:
    import polars as pl
    PlCallable : TypeAlias = Callable[[pl.DataFrame], pl.DataFrame]
    PdCallable : TypeAlias = Callable[[pd.DataFrame], pd.DataFrame]
    PlMapper : TypeAlias = Iterable[PlCallable] | PlCallable | None
    PdMapper : TypeAlias = Iterable[PdCallable] | PdCallable | None

    
__all__ = [
    'dfIOHandler', 'save_df', 'append_df', 'save_dfs_router',
    'load_df' , 'load_dfs' , 'load_df_pl' , 'load_dfs_pl' , 
    'load_df_max_date' , 'load_df_min_date' , 'dfs_to_excel'
]

def _is_parquet(path: strPath | io.BytesIO) -> bool:
    if isinstance(path, strPath):
        suffix = Path(path).suffix.lower()
        if suffix in ('.feather', '.ipc', '.arrow', '.parquet'):
            return suffix == '.parquet'
    return DF_SUFFIX == 'parquet'


class dfIOHandler:
    """Read a canonical raw table before applying the selected business mapper."""

    @classmethod
    def _load_arrow(
        cls, source: strPath | io.BytesIO, *, missing_ok: bool,
        logical_path: Path | None = None,
    ) -> pa.Table | None:
        path = snapshot_read_path(source)
        path_hint = logical_path or (Path(source) if isinstance(source, strPath) else None)
        if isinstance(path, strPath) and not Path(path).exists() and missing_ok:
            return None
        try:
            table = parquet.ParquetFile(path).read() if _is_parquet(source) else feather.read_table(path)
            return normalize_arrow(table, path=path_hint, strict=False)
        except Exception as error:
            Logger.error(f'Error loading {source}: {error}')
            raise

    @classmethod
    def load_pandas(
        cls, path: strPath | io.BytesIO, *, missing_ok=True, mapper: PdMapper = None,
        logical_path: Path | None = None,
    ) -> pd.DataFrame:
        """Read a flat pandas table and then apply any requested mapper."""
        table = cls._load_arrow(path, missing_ok=missing_ok, logical_path=logical_path)
        if table is None:
            return pd.DataFrame()
        frame = table.to_pandas()
        for field, values in zip(table.schema, table.columns, strict=True):
            if not values.null_count:
                continue
            dtype = frame[field.name].dtype
            if pa.types.is_integer(field.type) and pd.api.types.is_float_dtype(dtype):
                prefix = 'UInt' if pa.types.is_unsigned_integer(field.type) else 'Int'
                frame[field.name] = values.to_pandas(types_mapper=pd.ArrowDtype).astype(
                    f'{prefix}{field.type.bit_width}',
                )
            elif pa.types.is_boolean(field.type) and pd.api.types.is_object_dtype(dtype):
                frame[field.name] = values.to_pandas(types_mapper=pd.ArrowDtype).astype('boolean')
        return dfHandler.apply_mapper(frame, mapper)

    @classmethod
    def load_polars(
        cls, path: strPath | io.BytesIO, *, missing_ok=True, mapper: PlMapper = None,
    ) -> pl.DataFrame:
        """Read the same flat Arrow table into Polars before mapping."""
        import polars as pl

        table = cls._load_arrow(path, missing_ok=missing_ok)
        frame = pl.DataFrame() if table is None else pl.from_arrow(table)
        assert isinstance(frame, pl.DataFrame)
        return dfHandler.apply_mapper(frame, mapper)

    @classmethod
    def save_df(
        cls, df: pd.DataFrame | pl.DataFrame, path: strPath | io.BytesIO, *,
        compression: str | None = None,
    ) -> None:
        """Serialize a flat table and atomically publish filesystem outputs."""
        df = normalize_frame(df)
        target = Path(path) if isinstance(path, strPath) else None
        validate_write_path(df, target)
        table = frame_to_arrow(df)

        def write(destination: Path | io.BytesIO) -> None:
            if _is_parquet(path):
                parquet.write_table(table, destination, compression=compression or 'snappy')
            else:
                feather.write_feather(table, destination, compression=compression)

        if target is None:
            assert isinstance(path, io.BytesIO)
            write(path)
            return
        temporary = target.with_name(f'{target.name}.tmp.{os.getpid()}.{uuid4().hex[:8]}')
        with output_lock(target):
            try:
                write(temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def to_path_dict(cls , paths : strPaths) -> dict[int | Any, Path]:
        """convert paths list or dict to path dict"""
        if isinstance(paths , Mapping):
            return {key:Path(path) for key,path in paths.items()}
        else:
            try:
                return {path_date(p):Path(p) for p in paths}
            except Exception:
                return {i:Path(p) for i,p in enumerate(paths)}

    @classmethod
    def load_pandas_multiple(
        cls, paths: strPaths, *, accelerator: PandasAccelerator | None = 'thread',
        mapper: PdMapper = None, missing_ok: bool = True,
    ) -> dict[int | Any, pd.DataFrame]:
        """Read each partition in request order, retaining typed empty partitions."""
        # The former Polars accelerators now share Arrow decoding so that conversion
        # through Polars cannot lose pandas nullable/categorical dtype metadata.
        if accelerator == 'polars_thread':
            accelerator = 'thread'
        elif accelerator == 'polars':
            accelerator = None
        items = cls._existing_paths(paths, missing_ok)
        if snapshot_active():
            accelerator = None

        def loader(path: Path) -> pd.DataFrame:
            return cls.load_pandas(path, missing_ok=missing_ok, mapper=mapper)

        if accelerator == 'dask' and items:
            from dask.delayed import delayed
            from dask.base import compute
            values = compute([delayed(loader)(path) for path in items.values()])[0]
            return dict(zip(items, values))
        return cls._read_multiple(items, loader, accelerator)

    @classmethod
    def load_polars_multiple(
        cls, paths: strPaths, *, accelerator: PolarsAccelerator | None = 'thread',
        mapper: PlMapper = None, missing_ok: bool = True,
    ) -> dict[int | Any, pl.DataFrame]:
        """Normalize every partition before Polars concatenation or callbacks."""
        items = cls._existing_paths(paths, missing_ok)
        if snapshot_active() or accelerator == 'lazy':
            accelerator = None

        def loader(path: Path) -> pl.DataFrame:
            return cls.load_polars(path, missing_ok=missing_ok, mapper=mapper)

        return cls._read_multiple(items, loader, accelerator)

    @classmethod
    def _existing_paths(cls, paths: strPaths, missing_ok: bool) -> dict[int | Any, Path]:
        items = cls.to_path_dict(paths)
        existing = {}
        for key, path in items.items():
            if Path(snapshot_read_path(path)).exists():
                existing[key] = path
            elif not missing_ok:
                raise FileNotFoundError(path)
        return existing

    @staticmethod
    def _read_multiple[T](
        paths: dict[int | Any, Path], loader: Callable[[Path], T], accelerator: str | None,
    ) -> dict[int | Any, T]:
        if accelerator is None or not paths:
            return {key: loader(path) for key, path in paths.items()}
        if accelerator != 'thread':
            raise ValueError(f'Unsupported accelerator: {accelerator}')
        from concurrent.futures import ThreadPoolExecutor

        max_workers = min(MACHINE.max_workers, max(len(paths) // 5, 1))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return dict(zip(paths, pool.map(loader, paths.values())))


def save_df(
    df: pd.DataFrame | pl.DataFrame | None, path: strPath, *,
    overwrite=True, prefix: str | None = None, empty_ok=False,
    indent: int = 1, vb_level: lit.VerbosityLevel = 1, footnote=False,
) -> bool:
    """Validate even empty input, then publish under the table writer lock."""
    if df is None:
        return False
    df = normalize_frame(df)
    path = Path(path)
    if not empty_ok and len(df) == 0:
        return False
    validate_write_path(df, path)
    prefix = prefix or ''
    with output_lock(path):
        exists = path.exists()
        if exists and not overwrite:
            Logger.alert1(f'{prefix} File Exists: {path}', indent=indent, vb_level=vb_level)
            return False
        dfIOHandler.save_df(df, path)
    status = 'Overwritten ' if exists else 'File Created'
    _write_status(f'{prefix} {status}: {path}', indent, vb_level, footnote)
    return True


def _write_status(message: str, indent: int, vb_level: lit.VerbosityLevel, footnote: bool) -> None:
    if footnote:
        Logger.footnote(message, indent=indent, vb_level=vb_level)
    else:
        Logger.stdout(message, indent=indent, vb_level=vb_level, italic=True)


def append_df(
    df: pd.DataFrame | None, path: strPath, *,
    drop_duplicate_cols: list[str] | None = None, prefix: str | None = None,
    indent: int = 1, vb_level: lit.VerbosityLevel = 1, footnote=False,
) -> bool:
    """Append raw rows under the same lock as overwrite and migration."""
    if df is None:
        return False
    df = normalize_frame(df)
    if df.empty:
        return False
    path = Path(path)
    validate_write_path(df, path)
    with output_lock(path):
        if not path.exists():
            return save_df(df, path, prefix=prefix, indent=indent, vb_level=vb_level, footnote=footnote)
        df = pd.concat([dfIOHandler.load_pandas(path, missing_ok=False), df], ignore_index=True)
        if drop_duplicate_cols:
            df = df.drop_duplicates(subset=drop_duplicate_cols, keep='last', ignore_index=True)
        dfIOHandler.save_df(df, path)
    _write_status(f'{prefix or ""} Appended: {path}', indent, vb_level, footnote)
    return True


def load_df(
    path: strPath | strPaths, *,
    missing_ok=True, key_column: str | None = 'date', override_existing_key=False,
    accelerator: PandasAccelerator | None = 'thread', mapper: PdMapper = None,
) -> pd.DataFrame:
    """Read pandas data with optional per-partition key assignment and a single mapping."""
    if isinstance(path, strPath):
        frame = dfIOHandler.load_pandas(path, missing_ok=missing_ok)
    else:
        parts = dfIOHandler.load_pandas_multiple(
            path, accelerator=accelerator, missing_ok=missing_ok,
        )
        frames = []
        for key, part in parts.items():
            if key_column is not None and (override_existing_key or key_column not in part.columns):
                part = part.copy(deep=False)
                if key_column in part:
                    part[key_column] = key
                else:
                    part.insert(0, key_column, key)
            frames.append(part)
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return dfHandler.wrapped_mapper(mapper)(frame)


def load_dfs(
    paths: strPath | strPaths, *, accelerator: PandasAccelerator | None = 'thread',
    mapper: PdMapper = None, missing_ok: bool = True,
) -> dict[int | Any, pd.DataFrame]:
    """Read individually mapped pandas partitions in request order."""
    if isinstance(paths, strPath):
        paths = [paths]
    return dfIOHandler.load_pandas_multiple(
        paths, accelerator=accelerator, mapper=dfHandler.wrapped_mapper(mapper), missing_ok=missing_ok,
    )


def load_df_pl(
    path: strPath | strPaths, *,
    missing_ok=True, key_column: str | None = 'date', override_existing_key=False,
    accelerator: PolarsAccelerator | None = 'thread', mapper: PlMapper = None,
) -> pl.DataFrame:
    """Read Polars data with the same partition and mapping rules as pandas."""
    import polars as pl

    if isinstance(path, strPath):
        frame = dfIOHandler.load_polars(path, missing_ok=missing_ok)
    else:
        parts = dfIOHandler.load_polars_multiple(path, accelerator=accelerator, missing_ok=missing_ok)
        frames = []
        for key, part in parts.items():
            if key_column is not None and (override_existing_key or key_column not in part.columns):
                key_expr = pl.lit(key, dtype=pl.Int64 if isinstance(key, int) else None).alias(key_column)
                existing_key = key_column in part.columns
                if part.width:
                    part = part.with_columns(key_expr)
                else:
                    part = pl.DataFrame({key_column: [key]}).head(0)
                if not existing_key:
                    part = part.select(key_column, pl.exclude(key_column))
            frames.append(part)
        frame = pl.concat(frames, how='diagonal_relaxed') if frames else pl.DataFrame()
    return dfHandler.wrapped_mapper(mapper)(frame)


def load_dfs_pl(
    paths: strPath | strPaths, *, accelerator: PolarsAccelerator | None = 'thread',
    mapper: PlMapper = None, missing_ok: bool = True,
) -> dict[int | Any, pl.DataFrame]:
    """Read individually mapped Polars partitions in request order."""
    if isinstance(paths, strPath):
        paths = [paths]
    return dfIOHandler.load_polars_multiple(
        paths, accelerator=accelerator, mapper=dfHandler.wrapped_mapper(mapper), missing_ok=missing_ok,
    )


def load_df_max_date(path : strPath , key_column : str = 'date') -> int:
    """load dataframe from path"""
    path = Path(path)
    if not path.exists() or (df := load_df(path)).empty:
        return 19000101
    else:
        return int(max(df[key_column]))

def load_df_min_date(path : strPath , key_column : str = 'date') -> int:
    """load dataframe from path"""
    path = Path(path)
    if not path.exists() or (df := load_df(path)).empty:
        return 99991231
    else:
        return int(min(df[key_column]))

def dfs_to_excel(
    dfs : Mapping[str , pd.DataFrame | pl.DataFrame] , path : strPath , 
    mode : WriteMode = 'w' , sheet_prefix = '' , prefix : str | None = None , 
    indent : int = 1 , vb_level : lit.VerbosityLevel = 3
):
    """Write each DataFrame to a sheet; optionally log via ``Logger.footnote``.

    Returns:
        Output ``path``.
    """
    os.makedirs(os.path.dirname(path) , exist_ok=True)
    if mode == 'a': 
        mode = 'a' if os.path.exists(path) else 'w'
    with pd.ExcelWriter(path , 'openpyxl' , mode = mode) as writer:
        for key, value in dfs.items():
            if not isinstance(value , pd.DataFrame):
                value = value.to_pandas()
            value.to_excel(writer, sheet_name = f'{sheet_prefix}{key}')
    if prefix: 
        Logger.footnote(f'{prefix} saved to {path}' , indent = indent , vb_level = vb_level)
    return path

def save_dfs_router(
    dfs : Mapping[str , pd.DataFrame | pl.DataFrame] , path : strPath ,  * ,
    prefix : str | None = None , meta : dict[str, Any] | None = None , **kwargs) -> bool:
    """
    route the saving of multiple dataframes to the appropriate function
    """
    path = Path(path)
    if path.suffix == '.xlsx':
        if meta:
            Logger.alert1(f'{prefix} saving to {path} with meta: {meta} , please check if you should use tar instead')
        dfs_to_excel(dfs, path, prefix = prefix, **kwargs)
    elif path.name.endswith(TAR_SUFFIXES):
        from src.proj.db.io.tarfile import save_dfs_to_tar
        save_dfs_to_tar(dfs, path, meta = meta, prefix = prefix, **kwargs)
    else:
        raise ValueError(f'Unsupported suffix {path.suffix} for dfs save')
    return True
