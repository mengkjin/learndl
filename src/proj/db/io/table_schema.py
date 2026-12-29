"""Define the flat business-table contract and decode legacy Arrow index metadata."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

__all__ = [
    'TablePlan', 'TableSchemaError', 'frame_to_arrow', 'is_legacy_index_field', 'normalize_arrow',
    'normalize_frame', 'table_plan', 'validate_write_path',
]

_INDEX_FIELD = re.compile(r'__index_level_[0-9]+__')
_STOCK_MINUTE_KEYS = frozenset({'min', '5min', '10min', '15min', '30min', '60min'})
_HISTORICAL_BENCHMARKS = frozenset({
    'csi1000', 'csi1000_projected', 'csi2000', 'csi300', 'csi300_projected',
    'csi500', 'csi500_projected', 'csi800',
})


class TableSchemaError(ValueError):
    """The table has an ambiguous index, column, or business key."""


def is_legacy_index_field(name: object) -> bool:
    """Identify the reserved physical spelling of an unresolved Arrow index level."""
    return isinstance(name, str) and _INDEX_FIELD.fullmatch(name) is not None


def _check_columns(names) -> None:
    if any(not isinstance(name, str) for name in names) or len(names) != len(set(names)):
        raise TableSchemaError('Business columns must have unique, single-level string names')


@overload
def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame: ...


@overload
def normalize_frame(frame: pl.DataFrame) -> pl.DataFrame: ...


def normalize_frame(frame: pd.DataFrame | pl.DataFrame) -> pd.DataFrame | pl.DataFrame:
    """Flatten known index levels before any write or asynchronous submission."""
    if isinstance(frame, pl.DataFrame):
        _check_columns(frame.columns)
        return frame
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f'Expected a pandas or Polars DataFrame, got {type(frame).__name__}')
    _check_columns(frame.columns)
    if (isinstance(frame.index, pd.RangeIndex) and frame.index.name is None
            and frame.index.start == 0 and frame.index.step == 1):
        if len(frame) and not len(frame.columns):
            raise TableSchemaError('A nonempty business table requires at least one named column')
        return frame.rename_axis(columns=None) if frame.columns.name is not None else frame
    names = list(frame.index.names)
    if any(name is None for name in names):
        raise TableSchemaError('Unnamed index has no declared business meaning')
    _check_columns(names)
    columns = frame.copy(deep=False)
    columns.index = pd.RangeIndex(len(columns))
    columns.columns = columns.columns.rename(None)
    new_columns: dict[str, pd.Index] = {}
    for level, name in enumerate(names):
        assert isinstance(name, str)
        values = frame.index.get_level_values(level)
        if name in columns:
            existing = pd.Index(columns[name])
            if values.dtype != existing.dtype or not values.equals(existing):
                raise TableSchemaError(f'Index and column {name!r} differ in values or type')
        else:
            new_columns[name] = values
    if new_columns:
        columns = pd.concat([pd.DataFrame(new_columns, index=columns.index), columns], axis=1)
    return columns


def _table_location(path: Path | None) -> tuple[str, ...]:
    if path is not None:
        for index, part in enumerate(path.parts):
            if part in ('DataBase', 'Export', 'Interim', 'Miscellaneous'):
                return path.parts[index:]
    return ()


def _covariance(location: tuple[str, ...]) -> bool:
    return location[:3] == ('DataBase', 'DB_models', 'tushare_cne5_cov')


def _is_portfolio(location: tuple[str, ...]) -> bool:
    return location[:2] == ('Export', 'trading_portfolio')


def _is_sellside_partition(location: tuple[str, ...]) -> bool:
    return len(location) >= 4 and location[:2] == ('DataBase', 'DB_sellside') and not location[2].startswith('.')


def _required_columns(location: tuple[str, ...]) -> set[str]:
    if location[:2] == ('Export', 'stock_factor'):
        return {'secid'}
    if _covariance(location):
        return {'factor_name'}
    if (len(location) >= 3 and location[:2] in (('DataBase', 'DB_trade'), ('DataBase', 'DB_trade_ts'))
            and location[2] in _STOCK_MINUTE_KEYS):
        return {'secid', 'minute'}
    if _is_portfolio(location) or _is_sellside_partition(location):
        return {'secid'}
    return set()


def validate_write_path(frame: pd.DataFrame | pl.DataFrame, path: Path | None) -> None:
    """Require explicit keys for tables with a declared path-specific layout."""
    columns = set(frame.columns)
    location = _table_location(path)
    if missing := _required_columns(location) - columns:
        raise TableSchemaError(f'Missing business columns {sorted(missing)} in {path}')
    if _is_portfolio(location) and 'Unnamed: 0' in columns:
        raise TableSchemaError('Trading portfolio row ordinals must be removed by the producer')
    if any(map(is_legacy_index_field, columns)):
        raise TableSchemaError('Resolve legacy Arrow index placeholders before writing')


def frame_to_arrow(frame: pd.DataFrame | pl.DataFrame) -> pa.Table:
    """Encode business columns with pandas dtype metadata and no stored index."""
    frame = normalize_frame(frame)
    validate_write_path(frame, None)
    if isinstance(frame, pd.DataFrame):
        return pa.Table.from_pandas(frame, preserve_index=False)
    return frame.to_arrow()


def _disposable_rowid(location: tuple[str, ...], names: set[str]) -> bool:
    """Recognize old import/filter row numbers only where real keys already exist."""
    if len(location) < 3:
        return False
    root, source, key = location[:3]
    match root, source, key:
        case 'DataBase', 'DB_analyst' | 'DB_analyst_ts', 'report':
            required = {'secid', 'report_date', 'report_title'}
        case 'DataBase', 'DB_benchmark' | 'DB_benchmark_ts', key if key in _HISTORICAL_BENCHMARKS:
            required = {'secid', 'weight'}
        case 'DataBase', 'DB_index_daily' | 'DB_index_daily_ts', _:
            required = {'ts_code', 'trade_date'}
        case 'DataBase', 'DB_information' | 'DB_information_ts', 'futures_calendar.feather' | 'futures_calendar.parquet':
            required = {'exchange', 'cal_date'}
        case 'DataBase', 'DB_information' | 'DB_information_ts', key if Path(key).stem in {'futures_basic', 'index_basic'}:
            required = {'ts_code'}
        case 'DataBase', 'DB_sellside', 'dongfang.scores_v0' if (
            Path(location[-1]).stem == 'dongfang.scores_v0.20240508'
        ):
            required = {'date', 'secid'}
        case 'DataBase', 'DB_trade' | 'DB_trade_ts', 'zx_industry_index':
            required = {'ts_code', 'trade_date'}
        case 'DataBase', 'DB_trade_js', 'cb_min' | 'etf_min':
            required = {'secid', 'datadate', 'minute'}
        case 'Export', 'hidden_feature', _:
            required = {'secid', 'date'}
        case 'Miscellaneous', 'Rcquant', 'seclist':
            required = {'code', 'exchange'}
        case _:
            return False
    return required <= names


@dataclass(frozen=True)
class TablePlan:
    """A metadata-derived transform, followed by checks that require real rows."""

    schema: pa.Schema
    changed: bool
    source_fields: tuple[str, ...]
    duplicates: tuple[tuple[str, str], ...]
    ranges: tuple[tuple[str, range], ...]
    rowids: tuple[str, ...]
    portfolio_rowid: bool
    dongfang_rowid: bool
    covariance: bool
    partition_date: int | None

    def apply(self, table: pa.Table) -> pa.Table:
        for name, extent in self.ranges:
            if len(extent) != table.num_rows:
                raise TableSchemaError(f'Range metadata for {name!r} disagrees with the row count')
            table = table.append_column(name, pa.array(np.arange(extent.start, extent.stop, extent.step), type=pa.int64()))
        for existing, index in self.duplicates:
            left, right = table[existing], table[index]
            if left.type != right.type or not left.equals(right):
                raise TableSchemaError(f'Index and column {existing!r} differ in values or type')
        for name in self.rowids:
            if table[name].null_count:
                raise TableSchemaError(f'Legacy ordinal {name!r} contains nulls')
        if self.portfolio_rowid:
            _check_row_ordinals(table, 'Unnamed: 0', 1)
        if self.dongfang_rowid:
            _check_row_ordinals(table, self.rowids[0], 2)
            secids = table['secid']
            if secids.null_count or len(secids.unique()) != table.num_rows:
                raise TableSchemaError('Dongfang filtered export has invalid security keys')
        if self.covariance:
            row_name = self.source_fields[self.schema.names.index('factor_name')]
            labels = table[row_name].to_pylist()
            matrix_columns = set(self.schema.names) - {'factor_name'}
            if (any(not isinstance(label, str) for label in labels)
                    or len(set(labels)) != len(labels) or set(labels) != matrix_columns):
                raise TableSchemaError('CNE5 factor labels do not match the covariance columns')
        if self.partition_date is not None and table.num_rows:
            date = table[self.source_fields[self.schema.names.index('date')]]
            if date.null_count or any(value != self.partition_date for value in date.unique().to_pylist()):
                raise TableSchemaError(f'Explicit date disagrees with partition {self.partition_date}')
        if self.changed:
            table = table.select(self.source_fields).rename_columns(self.schema.names)
            table = table.replace_schema_metadata(self.schema.metadata)
        return table


def _check_row_ordinals(table: pa.Table, name: str, step: int) -> None:
    values = table[name]
    if not pa.types.is_integer(values.type) or not values.equals(
        pa.chunked_array([pa.array(np.arange(0, step * table.num_rows, step), type=values.type)])
    ):
        raise TableSchemaError(f'{name!r} does not match the verified row ordinal sequence')


def table_plan(schema: pa.Schema, *, path: Path | None = None, strict: bool = True) -> TablePlan:
    """Inspect an Arrow schema without loading record batches."""
    _check_columns(schema.names)
    location = _table_location(path)
    metadata = dict(schema.metadata or {})
    try:
        pandas_meta = json.loads(metadata.get(b'pandas', b'{}'))
    except (TypeError, ValueError) as error:
        raise TableSchemaError('Invalid Arrow pandas metadata') from error
    if not isinstance(pandas_meta, dict):
        raise TableSchemaError('Invalid Arrow pandas metadata')
    try:
        column_axes = pandas_meta.get('column_indexes', [])
        descriptors = {column['field_name']: column for column in pandas_meta.get('columns', [])}
        index_fields = pandas_meta.get('index_columns', [])
        if not isinstance(column_axes, list) or not isinstance(index_fields, list):
            raise TypeError('Expected lists for the Arrow pandas axes')
        if (any(not isinstance(axis, dict) or 'name' not in axis for axis in column_axes)
                or any('name' not in col for col in descriptors.values())):
            raise KeyError('Arrow pandas column or axis name is missing')
    except (TypeError, KeyError) as error:
        raise TableSchemaError('Invalid Arrow pandas axis metadata') from error
    if len(column_axes) > 1:
        raise TableSchemaError('Legacy table has multi-level column labels')
    index_names = {name for name in index_fields if isinstance(name, str)}
    physical = [name for name in schema.names if name not in index_names]
    if strict and any(map(is_legacy_index_field, physical)):
        raise TableSchemaError('Physical index placeholder has no index metadata')
    if any(name in descriptors and not isinstance(descriptors[name]['name'], str) for name in physical):
        raise TableSchemaError('Legacy table has non-string column labels')

    keys: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []
    ranges: list[tuple[str, range]] = []
    rowids: list[str] = []
    changed = bool(column_axes and column_axes[0]['name'] is not None)
    for level, field in enumerate(index_fields):
        if isinstance(field, dict):
            if field.get('kind') != 'range':
                raise TableSchemaError('Unrecognized virtual index')
            name = field.get('name')
            try:
                extent = range(field['start'], field['stop'], field['step'])
            except (KeyError, TypeError, ValueError) as error:
                raise TableSchemaError('Invalid virtual range index metadata') from error
            if name is None and extent.start == 0 and extent.step == 1:
                continue
            field = f'__index_level_{level}__'
            if field in schema.names:
                raise TableSchemaError(f'Virtual index field {field!r} conflicts with a stored column')
            ranges.append((field, extent))
        elif isinstance(field, str) and field in schema.names and field in descriptors:
            name = descriptors[field]['name']
        else:
            raise TableSchemaError(f'Unrecognized physical index field {field!r}')

        changed = True
        if name is None:
            if (len(index_fields) == 1 and field in schema.names
                    and pa.types.is_integer(schema.field(field).type)
                    and _disposable_rowid(location, set(physical))):
                rowids.append(field)
                continue
            if strict:
                raise TableSchemaError(f'Unnamed index {field!r} has no confirmed business meaning')
            name = field
        if not isinstance(name, str) or name in keys:
            raise TableSchemaError(f'Ambiguous index level {name!r}')
        if name in physical:
            duplicates.append((name, field))
        else:
            keys[name] = field

    fields = dict(keys)
    fields.update((name, name) for name in physical)
    if strict and any(map(is_legacy_index_field, keys)):
        raise TableSchemaError('Index level name is reserved for legacy placeholders')
    covariance = _covariance(location) and 'index' in fields
    if covariance:
        if 'factor_name' in fields:
            raise TableSchemaError('CNE5 table contains both index and factor_name')
        fields = {('factor_name' if name == 'index' else name): field for name, field in fields.items()}
        changed = True
    dongfang = bool(rowids) and location[:3] == ('DataBase', 'DB_sellside', 'dongfang.scores_v0')
    portfolio = _is_portfolio(location) and 'Unnamed: 0' in fields
    if portfolio:
        del fields['Unnamed: 0']
        changed = True
    if missing := _required_columns(location) - fields.keys():
        raise TableSchemaError(f'Missing business columns {sorted(missing)} in {path}')

    partition_date = None
    if strict and path and _is_sellside_partition(location) and 'date' in fields:
        part = path.stem.rsplit('.', 1)[-1]
        if len(part) == 8 and part.isdecimal():
            partition_date = int(part)

    if changed:
        if pandas_meta:
            pandas_meta['index_columns'] = []
            pandas_meta['column_indexes'] = []
            pandas_meta['columns'] = [
                descriptors.get(field, {'pandas_type': 'int64', 'numpy_type': 'int64', 'metadata': None})
                | {'name': name, 'field_name': name}
                for name, field in fields.items()
            ]
            metadata[b'pandas'] = json.dumps(pandas_meta).encode()
        arrow_fields = [
            schema.field(field).with_name(name) if field in schema.names else pa.field(name, pa.int64())
            for name, field in fields.items()
        ]
        schema = pa.schema(arrow_fields, metadata=metadata)
    return TablePlan(schema, changed, tuple(fields.values()), tuple(duplicates), tuple(ranges),
                     tuple(rowids), portfolio, dongfang, covariance, partition_date)


def normalize_arrow(table: pa.Table, *, path: Path | None = None, strict: bool = True) -> pa.Table:
    """Expose business keys from raw Arrow data without changing their stored values."""
    return table_plan(table.schema, path=path, strict=strict).apply(table)
