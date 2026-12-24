"""Cover the verified empty-date path in fixed holding repairs."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.data.preprocess import nightly_rebuild as rebuild
from src.data.util import DataBlock
from src.ops.nightly_factor_repair import Repair
from src.proj.db.io.mmap import ArrayMemoryMap

__all__ = []


class HoldingRebuildTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / 'X_holding.mmap'
        self.days = np.array([20260323, 20260324, 20260325, 20260326, 20260327, 20260330, 20260331])
        self.first, self.last = int(self.days[0]), int(self.days[-1])
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.job = Repair(db, Mock(), 0, revision='test')
        self.index = {'secid': np.array([1]), 'date': self.days, 'feature': np.array(['holding_mv'])}
        self.live = torch.full((1, 7, 1, 1), float('nan'))
        self.live[:, :5] = 3.
        self.month = self.live.clone()
        self.month[:, :5] = 5.
        self.save_live()
        self.process = Mock(side_effect=self.process_slice)
        processor = SimpleNamespace(load_start=self.first, load_end=self.last, pre_process=self.process)
        self.enterContext(patch.object(rebuild.PrePros, 'get_processor', return_value=processor))
        self.enterContext(patch.object(DataBlock, 'path_preprocess', return_value=self.path))
        self.enterContext(patch.object(rebuild, 'Dates', return_value=self.days))

    def save_live(self):
        ArrayMemoryMap.save(self.live, self.path, index=self.index)

    def process_slice(self, start, end):
        if start != self.first:
            return DataBlock()
        selected = self.days <= end
        return DataBlock(self.month[:, selected], self.index['secid'], self.days[selected], self.index['feature'])

    def publish(self, key='holding', **kwargs):
        return rebuild.rebuild_block(self.job, 'test', 'fit', key, repair_bounds=(self.first, self.last), **kwargs)

    def test_empty_tail_verified_and_rechecked_on_resume(self):
        def pause(unit):
            if unit.endswith('/publish'):
                raise InterruptedError

        hooks = rebuild.RebuildHooks(pause, Mock(), Mock())
        with self.assertRaises(InterruptedError):
            self.publish(hooks=hooks)
        layout = self.job.read('test_block', 'fit/holding/layout')
        assert isinstance(layout, dict)
        self.assertEqual(layout['verified_empty_dates'], [20260330, 20260331])
        self.assertTrue(self.job.read('test_block', 'fit/holding/copy/202603-20260323-20260327'))
        self.assertTrue(self.publish())
        self.assertEqual(self.process.call_count, 4)
        result = ArrayMemoryMap.load(self.path, index=True)
        np.testing.assert_array_equal(result['index']['date'], self.days)
        torch.testing.assert_close(result['values'], self.month, equal_nan=True)
        inode = self.path.stat().st_ino
        self.assertTrue(self.publish())
        self.assertEqual(self.path.stat().st_ino, inode)
        self.assertEqual(self.process.call_count, 4)

    def test_live_value_blocks_even_if_month_is_empty(self):
        self.live[:, -1] = 0.
        self.save_live()
        inode = self.path.stat().st_ino
        self.assertFalse(self.publish())
        self.assertIn('missing live dates', self.job.block_wait_reason)
        self.assertEqual(inode, self.path.stat().st_ino)
        self.assertIsNone(self.job.read('test_block', 'fit/holding/202603-20260330-20260331'))
        self.assertIsNone(self.job.read('test_block', 'fit/holding'))

    def test_recomputed_value_blocks_empty_tail(self):
        self.month[:, -1] = 2.
        self.assertFalse(self.publish())
        self.assertIsNone(self.job.read('test_block', 'fit/holding/publish_ready'))

    def test_changed_month_invalidates_saved_empty_layout(self):
        def pause(unit):
            if unit.endswith('/publish'):
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.publish(hooks=rebuild.RebuildHooks(pause, Mock(), Mock()))
        self.month[:, -1] = 7.
        self.assertFalse(self.publish())
        layout = self.job.read('test_block', 'fit/holding/layout')
        assert isinstance(layout, dict)
        self.assertNotIn('verified_empty_dates', layout)
        self.assertIsNone(self.job.read('test_block', 'fit/holding'))

    def test_partial_feature_evidence_blocks_empty_tail(self):
        def missing_feature(start, end):
            block = self.process_slice(start, end)
            if start == self.first and end == self.last:
                return DataBlock(block.values, block.secid, block.date, np.array(['other']))
            return block

        self.process.side_effect = missing_feature
        self.assertFalse(self.publish())

    def test_stale_populated_shard_blocks_then_repairs_only_affected_month(self):
        def pause(unit):
            if unit.endswith('/publish'):
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.publish(hooks=rebuild.RebuildHooks(pause, Mock(), Mock()))
        inode = self.path.stat().st_ino
        self.month[:, 0] = 7.
        self.assertFalse(self.publish())
        self.assertEqual(self.path.stat().st_ino, inode)
        for prefix in ('', 'copy/'):
            self.assertIsNone(self.job.read('test_block', f'fit/holding/{prefix}202603-20260323-20260327'))
        self.assertTrue(self.publish())
        torch.testing.assert_close(ArrayMemoryMap.load(self.path)['values'], self.month, equal_nan=True)

    def test_missing_feature_or_security_in_staged_shard_blocks(self):
        def pause(unit):
            if '/verify_empty/' in unit:
                raise InterruptedError

        for axis, dimension in [('secid', 0), ('feature', 3)]:
            with self.subTest(axis=axis):
                with self.assertRaises(InterruptedError):
                    self.publish(hooks=rebuild.RebuildHooks(pause, Mock(), Mock()))
                original = self.index[axis], self.live, self.month
                self.index[axis] = np.array([1, 2] if axis == 'secid' else ['holding_mv', 'holding_pct'])
                self.live = self.live.repeat_interleave(2, dim=dimension)
                self.month = self.month.repeat_interleave(2, dim=dimension)
                self.save_live()
                inode = self.path.stat().st_ino
                self.assertFalse(self.publish())
                self.assertEqual(self.path.stat().st_ino, inode)
                self.index[axis], self.live, self.month = original
                self.save_live()

    def test_empty_tail_retains_only_existing_live_dates(self):
        self.live = self.live[:, :-1]
        ArrayMemoryMap.save(self.live, self.path, index={**self.index, 'date': self.days[:-1]})
        self.assertTrue(self.publish())
        result = ArrayMemoryMap.load(self.path, index=True)
        np.testing.assert_array_equal(result['index']['date'], self.days[:-1])
        torch.testing.assert_close(result['values'], self.month[:, :-1], equal_nan=True)

    def test_populated_tail_also_reopens_previously_copied_head(self):
        def pause(unit):
            if unit.endswith('/publish'):
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.publish(hooks=rebuild.RebuildHooks(pause, Mock(), Mock()))
        self.month[:, 0] = 11.
        self.month[:, -1] = 7.
        self.assertFalse(self.publish())
        self.assertIsNone(self.job.read('test_block', 'fit/holding/202603-20260323-20260327'))
        self.process.side_effect = lambda start, end: DataBlock(
            self.month[:, (self.days >= start) & (self.days <= end)], self.index['secid'],
            self.days[(self.days >= start) & (self.days <= end)], self.index['feature'])
        self.assertTrue(self.publish())
        torch.testing.assert_close(ArrayMemoryMap.load(self.path)['values'], self.month, equal_nan=True)

    def test_no_wider_evidence_blocks(self):
        self.process.side_effect = lambda start, end: (
            DataBlock() if end == self.last else self.process_slice(start, end))
        self.assertFalse(self.publish())

    def test_live_replaced_during_verification_blocks(self):
        def replace(unit):
            if '/verify_empty/' in unit:
                self.live[:, -1] = 9.
                self.save_live()

        self.assertFalse(self.publish(hooks=rebuild.RebuildHooks(replace, Mock(), Mock())))
        self.assertEqual(ArrayMemoryMap.load(self.path)['values'][0, -1, 0, 0], 9.)
        self.assertIsNone(self.job.read('test_block', 'fit/holding'))

    def test_other_blocks_still_require_coverage(self):
        self.assertFalse(self.publish('other'))
        self.assertEqual(self.process.call_count, 2)
