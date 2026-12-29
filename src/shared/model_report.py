"""Read, write and preview model evaluation reports made of individual Feather tables."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, time, timedelta
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    'BASIC_REPORT', 'DETAIL_REPORT', 'REPORT_NAMES', 'legacy_model_reports', 'report_name',
    'resolve_report', 'ReportReader', 'write_report', 'write_report_snapshot', 'is_report_snapshot',
    'replace_sheets', 'convert_workbook',
]

BASIC_REPORT = 'basic_test.tar'
DETAIL_REPORT = 'detailed_alpha_data.tar'
REPORT_NAMES = frozenset({BASIC_REPORT, DETAIL_REPORT})
_LEGACY = ContextVar('legacy_model_reports', default=False)
_METADATA = b'learndl:model_report'
_MAX_PREVIEW = 128 * 1024**2


@contextmanager
def legacy_model_reports():
    """Allow frozen historical patch scripts to run against their original output contract."""
    token = _LEGACY.set(True)
    try:
        yield
    finally:
        _LEGACY.reset(token)


def report_name(name: str) -> str:
    return Path(name).with_suffix('.xlsx').name if _LEGACY.get() else name


def resolve_report(folder: Path, name: str = DETAIL_REPORT) -> Path:
    primary = folder / name
    legacy = primary.with_suffix('.xlsx')
    return legacy if not primary.is_file() and legacy.is_file() else primary


def _json_scalar(value):
    for kind in (datetime, date, time):
        if isinstance(value, kind):
            return {'type': kind.__name__, 'value': value.isoformat()}
    if isinstance(value, timedelta):
        return {'type': 'timedelta', 'value': value.total_seconds()}
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError(f'Unsupported report value {type(value).__name__}')


def _restore_scalar(value):
    if set(value) != {'type', 'value'}:
        return value
    if value['type'] == 'timedelta':
        return timedelta(seconds=value['value'])
    return {'date': date, 'datetime': datetime, 'time': time}[value['type']].fromisoformat(value['value'])


def _encode(frame, grid):
    import pandas as pd
    import pyarrow as pa
    from pyarrow.feather import write_feather

    physical = frame.copy(deep=False)
    columns = frame.columns
    if not columns.is_unique or not all(isinstance(name, str) for name in columns):
        physical.columns = [f'v{i}' for i in range(len(columns))]
    encoded = []
    for key in physical.select_dtypes(include=['object']).columns:
        try:
            values = pa.array(physical[key], from_pandas=True)
            if grid and pa.types.is_floating(values.type) and any(type(v) is int for v in physical[key]):
                encoded.append(key)
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            encoded.append(key)
        if key in encoded:
            physical[key] = [None if pd.isna(v) else json.dumps(v, default=_json_scalar) for v in physical[key]]
    table = pa.Table.from_pandas(physical, preserve_index=None)
    schema = dict(columns=columns.tolist(), names=list(columns.names),
                  levels=columns.nlevels, encoded=encoded, grid=grid,
                  object_columns=columns.dtype == object)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           _METADATA: json.dumps(schema, default=_json_scalar).encode()})
    buffer = BytesIO()
    write_feather(table, buffer, compression='lz4')
    return buffer.getvalue()


def _decode_table(table, schema, positions=None):
    import pandas as pd

    frame = table.to_pandas(integer_object_nulls=bool(schema['grid']))
    for key in schema['encoded']:
        if key in frame:
            values = [None if value is None else json.loads(value, object_hook=_restore_scalar) for value in frame[key]]
            frame[key] = pd.Series(values, index=frame.index, dtype=object)
    columns = schema['columns']
    if positions is not None:
        columns = [columns[i] for i in positions]
    if schema['levels'] > 1:
        frame.columns = pd.MultiIndex.from_tuples([tuple(v) for v in columns], names=schema['names'])
    else:
        dtype = object if schema.get('object_columns') else None
        frame.columns = pd.Index(columns, name=schema['names'][0], dtype=dtype)
    return frame


def _report_schema(schema):
    return json.loads((schema.metadata or {})[_METADATA], object_hook=_restore_scalar)


def _decode(source):
    from pyarrow.feather import read_table

    table = read_table(BytesIO(source.read()))
    schema = _report_schema(table.schema)
    return _decode_table(table, schema), bool(schema['grid'])


def _preview_frame(source, rows, columns):
    """Project before decompressing and slice Arrow batches before restoring pandas cells."""
    import pandas as pd
    from pyarrow import Table, ipc

    reader = ipc.open_file(source)
    arrow = reader.schema
    schema = _report_schema(arrow)
    grid = bool(schema['grid'])
    # Pandas stores explicit index levels after the data fields. A RangeIndex
    # lives in the metadata instead, even if the preview displays its name.
    count = len(schema['columns'])
    indexes = json.loads((arrow.metadata or {})[b'pandas'])['index_columns']
    range_index = next((index for index in indexes if isinstance(index, dict)), None)
    index_fields = list(range(count, len(arrow)))
    visible_indexes = len(index_fields) or int(range_index is not None and range_index['name'] is not None)
    data_columns = columns if grid else max(0, columns - visible_indexes)
    positions = list(range(min(count, data_columns)))
    fields = positions + index_fields
    if not fields:
        return pd.DataFrame(), grid
    selected = ipc.open_file(source, options=ipc.IpcReadOptions(included_fields=fields))
    remaining = rows if grid else max(0, rows - schema['levels'])
    batches = []
    for index in range(selected.num_record_batches):
        if remaining <= 0:
            break
        batch = selected.get_batch(index).slice(0, remaining)
        batches.append(batch)
        remaining -= batch.num_rows
    table = Table.from_batches(batches, schema=selected.schema)
    frame = _decode_table(table, schema, positions)
    if range_index is not None:
        start, step = range_index['start'], range_index['step']
        frame.index = pd.RangeIndex(start, start + len(frame) * step, step, name=range_index['name'])
    return frame, grid


def _write_members(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('wb') as file:
            with tarfile.open(fileobj=file, mode='w') as archive:
                for name, contents in members:
                    member = tarfile.TarInfo(name + '.feather')
                    member.size = len(contents)
                    archive.addfile(member, BytesIO(contents))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        from src.shared.file_ops import fsync_dir
        fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _member_name(name):
    if not name or name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError(f'Invalid report sheet {name!r}')
    return name


def write_report(path: Path, frames: Mapping) -> None:
    """Atomically publish a TAR with one Feather member per worksheet."""
    _write_members(path, ((_member_name(name), _encode(frame, False)) for name, frame in frames.items()))


def write_report_snapshot(path: Path, frame: pd.DataFrame) -> None:
    """Write an existing individual display snapshot, including its pandas headers."""
    from src.shared.file_ops import atomic_bytes

    if frame.empty:
        return
    buffer = BytesIO()
    frame.to_feather(buffer)
    atomic_bytes(path, buffer.getvalue())


def is_report_snapshot(path: Path) -> bool:
    """Recognize the individual Basic Test display exports in a model snapshot."""
    return (path.parent.name == 'basic_test' and path.parent.parent.name == 'snapshot'
            and path.suffix == '.feather'
            and (path.stem in ('test_summary', 'test_by_model') or path.stem.isdecimal()))


def replace_sheets(path: Path, frames: Mapping) -> None:
    """Replace selected tables atomically while retaining the other Feather members."""
    if path.suffix == '.xlsx':
        import pandas as pd
        from shutil import copy2
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / path.name
            copy2(path, staged)
            with pd.ExcelWriter(staged, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                for name, frame in frames.items():
                    frame.to_excel(writer, sheet_name=name)
            staged.replace(path)
        return
    with ReportReader(path) as report:
        _write_members(path, (
            (name, _encode(frames[name], False) if name in frames else report.member_bytes(name))
            for name in dict.fromkeys([*report.sheet_names, *frames])
        ))


def convert_workbook(source: Path, target: Path) -> None:
    """Preserve historical Excel cell grids, including index rows and multi-tier headers."""
    import pandas as pd
    from openpyxl import load_workbook

    book = load_workbook(source, read_only=True, data_only=True, keep_links=False)
    try:
        def members():
            for sheet in book.worksheets:
                rows = list(sheet.values)
                yield _member_name(sheet.title), _encode(pd.DataFrame(rows, dtype=object), True)
        _write_members(target, members())
    finally:
        book.close()


class ReportReader:
    """Open a Feather report or a historical Excel report and address tables by name."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def __enter__(self):
        if self.path.suffix == '.xlsx':
            import pandas as pd
            self.book = pd.ExcelFile(self.path)
            self.sheet_names = self.book.sheet_names
        else:
            try:
                self.archive = tarfile.open(self.path, mode='r:')
            except tarfile.TarError as error:
                raise ValueError(f'Invalid model report: {self.path}') from error
            try:
                self.members = {}
                for item in self.archive:
                    name = item.name.removesuffix('.feather')
                    if not item.isfile() or item.name == name or name in self.members:
                        raise ValueError('Invalid model report member')
                    self.members[_member_name(name)] = item
                self.sheet_names = list(self.members)
            except BaseException:
                self.archive.close()
                raise
        return self

    def __exit__(self, *exc):
        if self.path.suffix == '.xlsx':
            self.book.close()
        else:
            self.archive.close()

    def _extract(self, name):
        file = self.archive.extractfile(self.members[name])
        if file is None:
            raise ValueError(f'Missing report data for {name}')
        return file

    def member_bytes(self, name):
        with self._extract(name) as file:
            return file.read()

    def table(self, name):
        """Return an original DataFrame, or a historical worksheet with its first row as headers."""
        import pandas as pd
        if self.path.suffix == '.xlsx':
            return pd.read_excel(self.book, sheet_name=name)
        with self._extract(name) as file:
            frame, grid = _decode(file)
        if grid:
            # Use the Excel reader's parser for numeric text, empty cells and duplicate headers.
            # pandas exports TextParser at runtime but omits it from pandas-stubs.
            from pandas.io.parsers import TextParser  # pyright: ignore[reportAttributeAccessIssue]
            present = frame.notna()
            rows = present.any(axis=1).to_numpy().nonzero()[0]
            columns = present.any(axis=0).to_numpy().nonzero()[0]
            if not len(rows):
                return pd.DataFrame()
            cells = frame.iloc[:rows[-1] + 1, :columns[-1] + 1]
            data = cells.astype(object).where(cells.notna(), '').values.tolist()
            with TextParser(data, header=0, skip_blank_lines=False) as parser:
                return parser.read()
        if frame.index.name is not None or frame.index.nlevels > 1:
            return frame.reset_index()
        return frame

    def preview(self, name='', *, rows=40, columns=20):
        import pandas as pd

        if not self.sheet_names:
            raise ValueError('模型结果包没有可预览的工作表')
        name = name or self.sheet_names[0]
        if name not in self.members:
            raise ValueError('工作表不存在')
        if self.members[name].size > _MAX_PREVIEW:
            raise ValueError('工作表超过预览大小限制')
        with self._extract(name) as file:
            frame, grid = _preview_frame(file, rows, columns)
        if grid:
            visible = list(frame.itertuples(index=False, name=None))
        else:
            show_index = not isinstance(frame.index, pd.RangeIndex) or frame.index.name is not None
            levels = frame.index.nlevels if show_index else 0
            headers: list[list[object]] = [list(frame.columns.get_level_values(i)) for i in range(frame.columns.nlevels)]
            if show_index:
                headers = [[''] * levels + hdr for hdr in headers]
                headers[-1][:levels] = list(frame.index.names)
                frame = frame.reset_index()
            visible = [*headers, *frame.itertuples(index=False, name=None)]
        return {'sheets': self.sheet_names, 'sheet': name,
                'rows': [[str(value)[:1024] if pd.notna(value) else '' for value in row[:columns]] for row in visible[:rows]]}
