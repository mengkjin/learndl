"""Regression coverage for flat business keys and historical table reads."""

from __future__ import annotations

import io
import json
import tarfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from pyarrow import feather, parquet

from src.proj.db import DB, Load, Save
from src.proj.db.io.async_saver import AsyncSaver
from src.proj.db.io.dataframe import append_df, dfIOHandler, load_df_pl, load_dfs_pl
from src.proj.db.io.snapshot import ReadSnapshot
from src.proj.db.io.table_schema import TableSchemaError, normalize_arrow

__all__ = ['FlatTableStorageTest']


class FlatTableStorageTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch(
            'src.proj.db.interface.db_path.PATH',
            SimpleNamespace(db=self.root / 'DataBase', export=self.root / 'Export'),
        ))
        self.enterContext(patch(
            'src.proj.db.basic.code_mapper.MACHINE.dfdata.get',
            return_value={'837821': 920821, '920821': 999999},
        ))

    def assert_no_stored_index(self, table: pa.Table) -> None:
        metadata = json.loads((table.schema.metadata or {}).get(b'pandas', '{}'))
        self.assertEqual(metadata.get('index_columns', []), [])
        self.assertFalse(any(name.startswith('__index_level_') for name in table.column_names))

    def test_named_multi_index_lands_as_columns_with_types_and_values(self):
        source = pd.DataFrame({
            'score': [np.inf, -np.inf, np.nan],
            'count': pd.array([7, None, 2], dtype='Int16'),
            'stamp': pd.date_range('2026-01-01', periods=3, tz='UTC'),
        }, index=pd.MultiIndex.from_arrays([[7, 9, 7], [0, 1, 2]], names=['secid', 'minute']))
        expected = source.reset_index()
        for suffix in ('.feather', '.ipc', '.parquet'):
            with self.subTest(suffix=suffix):
                path = self.root / ('panel' + suffix)
                self.assertTrue(Save.df(source, path))
                raw = parquet.ParquetFile(path).read() if suffix == '.parquet' else feather.read_table(path)
                self.assert_no_stored_index(raw)
                pd.testing.assert_frame_equal(Load.pandas(path), expected)
                polars = Load.polars(path)
                self.assertEqual(polars.columns, expected.columns.to_list())
                self.assertEqual(polars.schema['count'], pl.Int16)
                self.assertEqual(polars['count'].to_list(), [7, None, 2])
        self.assertEqual(source.index.names, ['secid', 'minute'])

    def test_legacy_fastparquet_keeps_nullable_integer_width_and_values(self):
        path = self.root / 'legacy.parquet'
        count = 2**62 + 1
        frame = pd.DataFrame({
            'size': pd.array([count, None], dtype='Int64'),
            'eligible': pd.array([True, None], dtype='boolean'),
        }, index=pd.Index([7, 9], name='secid'))
        frame.to_parquet(path, engine='fastparquet')
        pd.testing.assert_frame_equal(Load.df(path), frame.reset_index())
        polars = Load.polars(path)
        self.assertEqual(polars['size'].to_list(), [count, None])
        self.assertEqual(polars['eligible'].to_list(), [True, None])

    def test_legacy_batch_reads_each_partition_in_order_and_maps_once(self):
        first, second = 20240104, 20240105
        indexed = DB.path('sellside', 'example', first)
        indexed.parent.mkdir(parents=True)
        original = pd.DataFrame({'secid': [837821, 7], 'score': [0.1, 0.2]}, index=pd.Index([first, first], name='date'))
        original.to_feather(indexed)
        self.assertTrue(DB.save(pd.DataFrame({'secid': [837821], 'score': [0.3]}), 'sellside', 'example', second))
        current = DB.path('sellside', 'example', second)
        paths = {second: current, first: indexed}
        expected = pd.DataFrame({'date': [second, first, first], 'secid': [920821, 920821, 7], 'score': [0.3, 0.1, 0.2]})

        for accelerator in (None, 'thread', 'polars', 'polars_thread'):
            pd.testing.assert_frame_equal(Load.df(paths, accelerator=accelerator), expected)
        for accelerator in (None, 'thread', 'lazy'):
            pd.testing.assert_frame_equal(Load.polars(paths, accelerator=accelerator).to_pandas(), expected)
            self.assertEqual(list(load_dfs_pl(paths, accelerator=accelerator)), list(paths))
        self.assertEqual(list(Load.dfs(paths)), list(paths))
        self.assertEqual(Load.df(paths, override_existing_key=True, key_column='score')['score'].tolist(), [second, first, first])
        self.assertEqual(Load.polars(paths, override_existing_key=True, key_column='score')['score'].to_list(), [second, first, first])
        self.assertEqual(DB.load('sellside', 'example', first)['secid'].tolist(), [920821, 7])
        self.assertEqual(DB.load_pl('sellside', 'example', first)['date'].to_list(), [first, first])
        self.assertEqual(DB.loads('sellside', 'example', dates=[first, second])['secid'].tolist(), [920821, 7, 920821])
        self.assertEqual(DB.loads_pl('sellside', 'example', dates=[first, second])['secid'].to_list(), [920821, 7, 920821])
        self.assertEqual(dfIOHandler.load_pandas(indexed)['secid'].tolist(), [837821, 7])

    def test_nullable_secid_mapping_preserves_missing_rows(self):
        path = self.root / 'nullable.feather'
        for dtype in (pa.int32(), pa.float64()):
            with self.subTest(dtype=dtype):
                feather.write_feather(pa.table({'secid': pa.array([837821, None, 7], type=dtype)}), path)
                pandas = Load.df(path)
                self.assertEqual(pandas['secid'].dropna().tolist(), [920821, 7])
                self.assertEqual(pandas['secid'].isna().tolist(), [False, True, False])
                self.assertEqual(Load.polars(path)['secid'].to_list(), [920821, None, 7])

    def test_virtual_date_index_is_validated_as_a_partition_key(self):
        path = self.root / 'DataBase' / 'DB_sellside' / 'virtual' / '2024' / 'virtual.20240104.feather'
        frame = pd.DataFrame({'secid': [7]}, index=pd.RangeIndex(20240104, 20240105, name='date'))
        raw = pa.Table.from_pandas(frame)
        self.assertEqual(normalize_arrow(raw, path=path)['date'].to_pylist(), [20240104])
        with self.assertRaisesRegex(TableSchemaError, 'disagrees with partition'):
            normalize_arrow(raw, path=path.with_name('virtual.20240105.feather'))

    def test_empty_partitions_keep_schema_and_snapshot_lazy_respects_frozen_source(self):
        path = self.root / 'typed.feather'
        frame = pl.DataFrame(schema={'secid': pl.Int64, 'value': pl.Float64})
        self.assertTrue(Save.df(frame, path, empty_ok=True))
        self.assertEqual(Load.polars({20240104: path}).schema, {'date': pl.Int64, **frame.schema})
        self.assertEqual(Load.pandas({20240104: path}).columns.to_list(), ['date', 'secid', 'value'])
        blank = self.root / 'blank.feather'
        self.assertTrue(Save.df(pd.DataFrame(), blank, empty_ok=True))
        self.assertEqual(load_df_pl({20240104: blank}, accelerator='lazy').shape, (0, 1))
        with self.assertRaises(FileNotFoundError):
            Load.df({20240104: self.root / 'missing.feather'}, missing_ok=False)
        snapshot = ReadSnapshot(self.root / 'snapshot', self.root)
        self.addCleanup(snapshot.close)
        with snapshot.activate():
            self.assertTrue(Load.polars({20240104: path}, accelerator='lazy').is_empty())
            Save.df(pl.DataFrame({'secid': [7], 'value': [2.0]}), path)
            self.assertTrue(Load.polars({20240104: path}, accelerator='lazy').is_empty())
        self.assertEqual(Load.polars({20240104: path}, accelerator='lazy').height, 1)

    def test_conflict_ambiguity_and_series_are_checked_before_writing(self):
        path = self.root / 'existing.feather'
        valid = pd.DataFrame({'secid': [7], 'score': [2.5]})
        Save.df(valid, path)
        before = path.read_bytes()
        for frame in (
            pd.DataFrame({'secid': [9]}, index=pd.Index([7], name='secid')),
            pd.DataFrame({'score': [2.5]}, index=pd.Index([7])),
            pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([('a', 'b')])),
            pd.DataFrame([[1, 2]], columns=['same', 'same']),
            pd.DataFrame(index=pd.RangeIndex(1)),
        ):
            with self.subTest(frame=frame), self.assertRaises(TableSchemaError):
                Save.df(frame, path)
        for series in (pd.Series(dtype=float), pd.Series([1], name='secid')):
            bad = cast(pd.DataFrame, series)
            with self.assertRaises(TypeError):
                Save.df(bad, path)
            with self.assertRaises(TypeError):
                Save.df(bad, path, async_save=True)
        self.assertEqual(path.read_bytes(), before)
        same_key = valid.set_index('secid', drop=False)
        self.assertTrue(Save.df(same_key, path))
        self.assert_no_stored_index(feather.read_table(path))
        pd.testing.assert_frame_equal(Load.df(path), valid)

    def test_tar_and_async_output_are_atomic_with_validation(self):
        path = self.root / 'tables.tar'
        key_table = pd.DataFrame({'v': [1]}, index=pd.Index([7], name='secid'))
        indexed = {'first': key_table, 'second': pl.DataFrame({'secid': [9], 'v': [2]})}
        future = Save.dfs(indexed, path, async_save=True, meta={'note': 'schema'})
        assert isinstance(future, Future)
        self.assertTrue(future.result())
        self.assertEqual(Load.tar_meta(path), {'note': 'schema'})
        with tarfile.open(path) as tar:
            for name in indexed:
                stream = tar.extractfile(name)
                assert stream is not None
                self.assert_no_stored_index(feather.read_table(io.BytesIO(stream.read())))
        self.assertEqual(list(Load.dfs(path)), list(indexed))
        before = path.read_bytes()
        with self.assertRaises(TableSchemaError):
            Save.dfs({'bad': key_table.rename_axis(None)}, path, async_save=True)
        with patch.object(feather, 'write_feather', side_effect=OSError('disk failure')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                with AsyncSaver.verified_writes():
                    Save.dfs(indexed, path, async_save=True)
        self.assertEqual(path.read_bytes(), before)

    def test_append_serializes_concurrent_updates_without_remapping(self):
        path = self.root / 'append.feather'
        pd.DataFrame({'v': [0]}, index=pd.Index([837821], name='secid')).to_feather(path)

        def append(value: int):
            return append_df(pd.DataFrame({'secid': [7], 'v': [value]}), path)

        with ThreadPoolExecutor(4) as workers:
            self.assertTrue(all(workers.map(append, range(1, 13))))
        frame = dfIOHandler.load_pandas(path)
        self.assertEqual(frame['secid'][0], 837821)
        self.assertEqual(sorted(frame['v']), list(range(13)))
        self.assert_no_stored_index(feather.read_table(path))

    def test_unknown_legacy_index_is_exposed_and_cannot_be_silently_saved(self):
        source = self.root / 'unknown.feather'
        pd.DataFrame({'index': [22]}, index=pd.Index([71])).to_feather(source)
        expected = pd.DataFrame({'__index_level_0__': [71], 'index': [22]})
        pd.testing.assert_frame_equal(Load.pandas(source), expected)
        pd.testing.assert_frame_equal(Load.polars(source).to_pandas(), expected)
        with self.assertRaisesRegex(TableSchemaError, 'confirmed business meaning'):
            normalize_arrow(feather.read_table(source))
        with self.assertRaisesRegex(TableSchemaError, 'Resolve legacy'):
            Save.df(Load.df(source), self.root / 'destination.feather')
