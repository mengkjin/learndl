"""Exercise legacy raw caches, authoritative daily repairs and retry on isolated hosts."""
from __future__ import annotations

import runpy
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.automation.version_patch import Context
from src.data.loader.loader import FrameLoader
from src.data.util.classes.data_block import DataBlock
from src.proj import PATH, Save


class RawCacheMigrationTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.ctx = Context(root, '0.7.23', '0.7.24', root / 'log', root / 'backup')
        self.raw = root / PATH.datablock.relative_to(PATH.production) / 'raw'
        self.raw.mkdir(parents=True)
        self.api = runpy.run_path(str(PATH.scpt / '.version_patch/0.7.24/001_migrate_raw_caches.py'))

    def run_patch(self):
        self.api['apply'](self.ctx)
        self.assertTrue(self.api['verify'](self.ctx))

    def write(self, name, dates, values):
        path = self.raw / name
        axes = dict(date=np.array(dates), secid=np.array([1]), feature=np.array(['close']))
        data = torch.tensor(values, dtype=torch.float32).reshape(1, len(dates), 1, 1)
        if path.suffix == '.mmap':
            Save.mmap(data, path, index=axes)
        elif path.suffix == '.pt':
            torch.save(dict(values=data, **axes), path)
        else:
            pd.DataFrame({'date': dates, 'secid': 1, 'close': values}).to_feather(path)
        return path

    def test_rename_all_formats_without_copy_and_replay(self):
        for ext in ('mmap', 'pt', 'feather'):
            with self.subTest(ext=ext):
                old = self.write(f'trade_ts.day_val.{ext}', [20240102], [7.])
                inode = old.stat().st_ino
                self.run_patch()
                self.run_patch()
                target = self.raw / f'trade.day_val.{ext}'
                self.assertEqual(target.stat().st_ino, inode)
                target.rename(self.raw / f'unrelated.{ext}')

    def test_canonical_superset_with_nan_deduplicates_without_db(self):
        old = self.write('trade_ts.day.pt', [20240102], [float('nan')])
        new = self.write('trade.day.mmap', [20240102, 20240103], [float('nan'), 9.])
        inode = new.stat().st_ino
        with patch.object(DataBlock, 'load_from_db', side_effect=AssertionError('unexpected source read')):
            self.run_patch()
        self.assertFalse(old.exists())
        self.assertEqual(new.stat().st_ino, inode)

    def test_repair_missing_and_conflicting_dates_from_source(self):
        dates = [20240102, 20240103, 20240104]
        self.write('trade_ts.day.mmap', dates[:2], [1., 2.])
        new = self.write('trade.day.pt', dates[1:], [3., 4.])

        def source(src, key, *, dates, vb_level):
            return DataBlock(torch.tensor([10.]).reshape(1, 1, 1, 1), [1], dates, ['close'])
        with patch.object(DataBlock, 'load_from_db', side_effect=source):
            self.run_patch()
        self.assertFalse(new.exists())
        result = self.api['_read'](self.raw / 'trade.day.mmap')
        self.assertEqual(result.date.tolist(), dates)
        self.assertEqual(result.values.flatten().tolist(), [10., 10., 4.])
        self.run_patch()

    def test_missing_source_preserves_both_then_retry_keeps_valid_new(self):
        old = self.write('trade_ts.day.pt', [20240102], [0.])
        new = self.write('trade.day.feather', [20240102], [1.])
        with patch.object(DataBlock, 'load_from_db', return_value=DataBlock()), self.assertRaisesRegex(ValueError, 'missing source'):
            self.api['apply'](self.ctx)
        self.assertTrue(old.exists())
        self.assertTrue(new.exists())
        with patch.object(DataBlock, 'load_from_db', return_value=self.api['_read'](new)):
            self.run_patch()
        self.assertTrue(new.exists())
        self.assertFalse(old.exists())

    def test_recover_interrupted_canonical_swap(self):
        old = self.write('trade_ts.day.pt', [20240102], [1.])
        new = self.write('trade.day.mmap', [20240102], [1.])
        work = self.raw / '.raw-cache-0.7.24-day'
        work.mkdir()
        (work / 'owned').write_bytes(b'learndl-0.7.24/001')
        new.rename(work / 'previous.mmap')
        self.run_patch()
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())

    def test_reordered_axes_do_not_trigger_database_read(self):
        date = [20240102]
        for name, secid, features, values in (
            ('trade_ts.day.pt', [10, 20], ['open', 'close'], [[1., 2.], [3., 4.]]),
            ('trade.day.pt', [20, 10], ['close', 'open'], [[4., 3.], [2., 1.]]),
        ):
            torch.save(dict(date=date, secid=secid, feature=features,
                            values=torch.tensor(values).reshape(2, 1, 1, 2)), self.raw / name)
        with patch.object(DataBlock, 'load_from_db', side_effect=AssertionError('unexpected source read')):
            self.run_patch()

    def test_empty_host_does_not_create_any_caches(self):
        self.raw.rmdir()
        self.run_patch()
        self.assertFalse(self.raw.exists())

    def test_malformed_cache_preserved(self):
        old = self.write('trade_ts.day.mmap', [20240102], [1.])
        (old / 'values/data.bin').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.api['apply'](self.ctx)
        self.assertTrue(old.exists())

    def test_frame_loader_accepts_legacy_names_before_and_after_rename(self):
        db = self.ctx.root / 'db'
        with patch.object(PATH, 'db', db):
            old = db / 'DB_trade_ts'
            (old / 'day').mkdir(parents=True)
            FrameLoader('trade', 'day')
            old.rename(db / 'DB_trade')
            folder = db / 'DB_trade/day/2024'
            folder.mkdir()
            pd.DataFrame({'secid': [1], 'close': [2.]}).to_feather(folder / 'day.20240102.feather')
            result = FrameLoader('trade_ts', 'day').load(start=20240102, end=20240102)
            self.assertEqual(result['close'].tolist(), [2.])
