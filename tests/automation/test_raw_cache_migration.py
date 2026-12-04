"""Exercise legacy raw caches, legacy-first rename and retry on isolated hosts."""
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

    def test_legacy_wins_and_business_load_extends_missing_date(self):
        from src.data.util.classes import data_block
        from types import SimpleNamespace

        days = [20240102, 20240103, 20240104]
        old = self.write('trade_ts.day.mmap', days[:2], [1., 2.])
        inode = old.stat().st_ino
        new = self.write('trade.day.pt', days[1:], [99., 4.])
        work = self.raw / '.raw-cache-0.7.24-day'
        work.mkdir()
        (work / 'owned').write_bytes(b'learndl-0.7.24/001')
        (work / '20240102.pkl').write_bytes(b'partial')
        with patch.object(DataBlock, 'load_from_db', side_effect=AssertionError('source read during patch')):
            self.run_patch()
            self.run_patch()
        self.assertFalse(work.exists())
        self.assertFalse(new.exists())
        self.assertEqual((self.raw / 'trade.day.mmap').stat().st_ino, inode)
        fresh = DataBlock(torch.tensor([4.]).reshape(1, 1, 1, 1), [1], days[-1:], ['close'])
        with (patch.object(data_block, 'PATH', SimpleNamespace(datablock=self.raw.parent)),
              patch.object(data_block, 'FREQUENT_MIN_DATES', 1),
              patch.object(DataBlock, 'load_from_db', return_value=fresh) as source):
            block = DataBlock.load_raw('trade', 'day', dates=days)
            self.assertEqual(list(source.call_args.kwargs['dates']), days[-1:])
            source.assert_called_once()
            self.assertEqual(block.values.flatten().tolist(), [1., 2., 4.])

    def test_canonical_only_field_survives_interrupted_publication_and_business_read(self):
        from types import SimpleNamespace
        from src.data.util.classes import data_block

        day = 20240102
        self.write('trade_ts.day.pt', [day], [1.])
        canonical = self.raw / 'trade.day.feather'
        pd.DataFrame({'date': [day], 'secid': [1], 'close': [3.], 'market_value': [99.]}).to_feather(canonical)
        original = Path.rename

        def interrupt(path, target):
            if path.name == 'merged.mmap':
                raise OSError('before publication')
            return original(path, target)

        with patch.object(Path, 'rename', interrupt), self.assertRaisesRegex(OSError, 'before publication'):
            self.api['apply'](self.ctx)
        with (patch.object(data_block, 'PATH', SimpleNamespace(datablock=self.raw.parent)),
              patch.object(data_block, 'FREQUENT_MIN_DATES', 1),
              patch.object(DataBlock, 'load_from_db', side_effect=AssertionError('unexpected DB read'))):
            self.run_patch()
            self.run_patch()
            block = DataBlock.load_raw('trade', 'day', dates=[day], feature=['close', 'market_value'])
            self.assertEqual(block.values.flatten().tolist(), [1., 99.])

    def test_divergent_cache_backfills_only_incomplete_dates_and_keeps_inputs_on_failure(self):
        days = [20240102, 20240103]
        legacy = self.write('trade_ts.day.pt', days, [5., 6.])
        canonical = self.raw / 'trade.day.feather'
        pd.DataFrame({'date': days[1:], 'secid': [1], 'value': [99.]}).to_feather(canonical)
        with patch.object(DataBlock, 'load_from_db', return_value=DataBlock()), self.assertRaisesRegex(ValueError, '20240102'):
            self.api['apply'](self.ctx)
        self.assertTrue(legacy.is_file())
        self.assertTrue(canonical.is_file())
        fresh = DataBlock(torch.tensor([70.]).reshape(1, 1, 1, 1), [1], days[:1], ['value'])
        with patch.object(DataBlock, 'load_from_db', return_value=fresh) as source:
            self.run_patch()
            source.assert_called_once_with('trade', 'day', dates=days[:1], vb_level='never')
        merged = self.api['_read'](self.raw / 'trade.day.mmap')
        self.assertEqual(merged.values.flatten().tolist(), [5., 70., 6., 99.])

    def test_recover_interrupted_canonical_swap(self):
        old = self.write('trade_ts.day.pt', [20240102], [1.])
        new = self.write('trade.day.mmap', [20240102], [9.])
        work = self.raw / '.raw-cache-0.7.24-day'
        work.mkdir()
        (work / 'owned').write_bytes(b'learndl-0.7.24/001')
        new.rename(work / 'previous.mmap')
        self.run_patch()
        self.assertFalse(old.exists())
        self.assertFalse(new.exists())
        self.assertEqual(self.api['_read'](self.raw / 'trade.day.pt').values.item(), 1.)

    def test_retry_after_quick_swap_interruption(self):
        old = self.write('trade_ts.day.pt', [20240102], [3.])
        newer = self.write('trade.day.pt', [20240103], [4.])
        inode = old.stat().st_ino
        original = Path.rename
        def interrupt(path, dst):
            if path == old:
                raise OSError('interrupted')
            return original(path, dst)
        with patch.object(Path, 'rename', interrupt), self.assertRaisesRegex(OSError, 'interrupted'):
            self.api['apply'](self.ctx)
        self.run_patch()
        self.assertEqual(newer.stat().st_ino, inode)
        self.assertFalse(old.exists())

    def test_original_success_receipt_remains_valid(self):
        from src.automation import version_patch

        item = version_patch.discover(PATH.main, '0.7.24')['0.7.24/001']
        self.assertTrue(version_patch._matches_success(item, item.relative_path,
                        '10fdd000027f07aba376b13c3af37683d86cf688c562ccb2e368100814bfbbf8'))
        self.assertTrue(version_patch._matches_success(item, item.relative_path,
                        '9d871c4eb040d1d254646f52a315dd4c7154ca521b1b6661296b5baa0dcf2014'))
        self.assertFalse(version_patch._matches_success(item, item.relative_path, 'unknown'))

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
