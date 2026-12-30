"""Exercise ST microcap replay with temporary history and the real market shard writer."""
from __future__ import annotations

__all__ = []

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from src.ops.maintenance_jobs import st_microcap as job
from src.proj import Save


class MicrocapHistoryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.index = self.root / 'microcap_400.feather'
        self.dates = [20240104, 20240105]
        # The preprocessor bounds a new shard by the host's last trade partition.
        self.enterContext(patch.object(job.CALENDAR, 'updated', return_value=self.dates[-1]))
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock()
        self.book = job.Repair(db, self.guard, 0, revision='test')
        self.book.mark('scope', 'dates', self.dates)
        self.book.mark('complete', 'microcap', dict(returns=job._return_digest(pd.Series([1., -2.], index=self.dates))))
        self.enterContext(patch.object(job, 'PATH', SimpleNamespace(datacache=self.root)))
        self.enterContext(patch.object(job.DB, 'path', side_effect=lambda src, key, *dates:
                                       self.index if key == 'microcap_400' else self.root / f'{key}-{dates}'))
        self.enterContext(patch.object(job.DataBlock, 'path_preprocess', side_effect=lambda key, frame, **_:
                                       self.root / frame / 'X_market.mmap'))
        self.saved = self.enterContext(patch.object(self.book, 'publish',
                                      side_effect=lambda frame, *args, **kwargs: Save.df(frame, self.index)))

    def test_exclusion_receipts_resume_and_publication_conflict(self):
        original = pd.DataFrame({'trade_date': [20240103, 20240104], 'pct_chg': [5., 1.]})
        Save.df(original, self.index)
        quotes = pd.DataFrame({'secid': [1, 2, 3], 'free_cap': [1., 2., 3.]})

        def load(src, key, day, **_):
            return pd.DataFrame({'secid': [1, 2, 3], 'close': [10., 10., 10. + day - 20240103], 'adjfactor': 1.})

        self.enterContext(patch.object(job.DB, 'load', side_effect=load))
        self.enterContext(patch.object(job.MicroCap_400, 'selection_inputs', return_value=(quotes, 2)))
        info = job.DATAVENDOR.INFO
        self.enterContext(patch.object(info, 'get_st', return_value=pd.DataFrame({'secid': []})))
        new = self.enterContext(patch.object(info, 'get_data_exclusions', return_value=pd.DataFrame({'secid': [1]})))
        self.guard.side_effect = [None, RuntimeError('pause')]
        with self.assertRaisesRegex(RuntimeError, 'pause'):
            job.microcap(self.book)
        self.saved.assert_not_called()
        first = self.book.read('microcap', '20240104')
        self.assertIsNotNone(first)
        assert first
        self.assertEqual((first['signal'], first['holdings_date']), (20240102, 20240103))
        self.assertEqual((first['entered'], first['exited']), ([3], [1]))
        self.assertTrue(first['baseline_differs'])
        self.assertAlmostEqual(first['pct_chg'], 5.)
        self.guard.side_effect = None
        with patch.object(job, 'digest', side_effect=['before', 'conflict']):
            with self.assertRaisesRegex(RuntimeError, 'changed during replay'):
                job.microcap(self.book)
        self.saved.assert_not_called()
        self.assertTrue(job.microcap(self.book))
        self.assertTrue(job.microcap(self.book))
        self.saved.assert_called_once()
        self.assertEqual(new.call_count, 2)
        result = pd.read_feather(self.index)
        np.testing.assert_allclose(result.pct_chg, [5., 5., 50 / 11])

    def test_stale_price_blocks_without_writes(self):
        def load(src, key, day, **_):
            return pd.DataFrame({'secid': [1], 'close': [1. if key == 'day' else 2.], 'adjfactor': [1.]})

        with (patch.object(job.DB, 'load', side_effect=load),
              patch.object(job.DB, 'save') as save, self.assertRaisesRegex(ValueError, 'stale adjusted close')):
            job._endpoint(20240104, pd.Index([1]), {})
        save.assert_not_called()

    def test_changed_historical_return_blocks_market_on_resume(self):
        Save.df(pd.DataFrame({'trade_date': self.dates, 'pct_chg': [1., -1.]}), self.index)
        with patch.object(job, '_publish_market') as publish, self.assertRaisesRegex(ValueError, 'after verification'):
            job.market(self.book)
        publish.assert_not_called()

    def test_real_market_writer_preserves_other_channels_and_scoped_cache(self):
        Save.df(pd.DataFrame({'trade_date': self.dates, 'pct_chg': [1., -2.]}), self.index)
        fields = [*job.PrePro_market.RISK_FEATURES, *job.PrePro_market.INDEX_SOURCES]
        index = {'date': np.array([20240103, *self.dates]), 'secid': np.array([0]), 'feature': np.array(fields)}
        original = torch.ones((1, 3, 1, len(fields)))
        original[0, 2, 0, 1] = torch.nan
        for frame in ('fit', 'predict'):
            Save.mmap(original, self.root / frame / 'X_market.mmap', index=index)
        records = {'a': dict(type='module_data', data_type_list=['market']),
                   'b': dict(type='module_data', data_type_list=['factormarket'])}
        (self.root / 'cache_metadata.json').write_text(json.dumps(records))
        for key in records:
            (self.root / key).mkdir()
            (self.root / key / 'data.pt').write_bytes(b'cached')
            (self.root / key / 'metadata.json').write_text('{}')
        self.assertTrue(job.market(self.book))
        with patch.object(job, 'rebuild_data_block') as rebuild:
            self.assertTrue(job.market(self.book))
            rebuild.assert_not_called()
        expected = original.numpy().copy()
        expected[0, 1:, 0, -1] = np.log1p([0.01, -0.02])
        for frame in ('fit', 'predict'):
            result = job.DataBlock.load_preprocess('market', frame)
            np.testing.assert_array_equal(result.values.numpy(), expected)
            self.assertEqual(len(list((self.root / frame).glob('.*_backup/X_market.mmap'))), 1)
        self.assertFalse((self.root / 'a' / 'data.pt').exists())
        self.assertFalse((self.root / 'a' / 'metadata.json').exists())
        self.assertEqual((self.root / '.test_backup/a/data.pt').read_bytes(), b'cached')
        self.assertEqual((self.root / 'b/data.pt').read_bytes(), b'cached')

    def test_first_build_rechecks_inputs_before_switching(self):
        Save.df(pd.DataFrame({'trade_date': self.dates, 'pct_chg': [1., -2.]}), self.index)
        processor = job.PrePro_market
        self.enterContext(patch.object(processor, 'start_date', return_value=self.dates[0]))
        self.enterContext(patch.object(processor, '_load_risk_frame', return_value=pd.DataFrame(
            {name: [1., 2.] for name in processor.RISK_FEATURES}, index=self.dates)))
        self.enterContext(patch.object(processor, '_load_index_logret', return_value=pd.Series([0., 0.], index=self.dates)))
        changed = job.DB.path(*processor.RISK_DB)
        writer = job.rebuild_data_block

        def race(*args, **kwargs):
            changed.write_bytes(b'new risk source')
            return writer(*args, **kwargs)

        with patch.object(job, 'rebuild_data_block', side_effect=race):
            self.assertFalse(job.market(self.book))
        self.assertIn('changed', self.book.block_wait_reason)
        self.assertFalse((self.root / 'fit/X_market.mmap').exists())
        self.assertTrue(job.market(self.book))
        for frame in ('fit', 'predict'):
            result = job.DataBlock.load_preprocess('market', frame)
            np.testing.assert_allclose(result.values[0, :, 0, -1].numpy(), np.log1p([0.01, -0.02]))

    def test_missing_opening_price_cannot_cross_listing_boundary(self):
        def load(src, key, day, **_):
            if key == 'adjprice':
                return pd.DataFrame()
            return pd.DataFrame({'secid': [2], 'close': [1.], 'adjfactor': [1.]})

        with (patch.object(job.DB, 'load', side_effect=load), patch.object(job.DB, 'save') as save,
              patch.object(job.DATAVENDOR.INFO, 'get_desc', return_value=pd.DataFrame(index=[2])),
              self.assertRaisesRegex(ValueError, 'no verified opening price')):
            job._endpoint(20041231, pd.Index([1]), {})
        save.assert_not_called()

    def test_partial_fit_extends_coverage_without_replacing_existing_risk(self):
        Save.df(pd.DataFrame({'trade_date': self.dates, 'pct_chg': [1., -2.]}), self.index)
        processor = job.PrePro_market
        fields = [*processor.RISK_FEATURES, *processor.INDEX_SOURCES]
        self.enterContext(patch.object(processor, '_load_risk_frame', return_value=pd.DataFrame(
            {name: [8., 9.] for name in processor.RISK_FEATURES}, index=self.dates)))
        self.enterContext(patch.object(processor, '_load_index_logret', return_value=pd.Series([0., 0.], index=self.dates)))
        index = {'date': np.array([20240105]), 'secid': np.array([0]), 'feature': np.array(fields)}
        Save.mmap(torch.ones((1, 1, 1, len(fields))), self.root / 'fit/X_market.mmap', index=index)
        source = job.digest(self.index)
        assert source
        values = pd.Series([1., -2.], index=self.dates)
        self.assertTrue(job._publish_market(self.book, 'fit', values, source))
        result = job.DataBlock.load_preprocess('market', 'fit')
        np.testing.assert_array_equal(result.date, self.dates)
        np.testing.assert_array_equal(result.values[0, :, 0, 0].numpy(), [8., 1.])
        np.testing.assert_allclose(result.values[0, :, 0, -1].numpy(), np.log1p([0.01, -0.02]))

    def test_legacy_index_first_order_survives_gap_fill_and_retry(self):
        Save.df(pd.DataFrame({'trade_date': self.dates, 'pct_chg': [1., -2.]}), self.index)
        processor = job.PrePro_market
        fields = [*processor.INDEX_SOURCES, *processor.RISK_FEATURES]
        risk = pd.DataFrame({name: [i + 10., i + 20.] for i, name in enumerate(processor.RISK_FEATURES)},
                            index=self.dates)
        self.enterContext(patch.object(processor, '_load_risk_frame', return_value=risk))
        self.enterContext(patch.object(processor, '_load_index_logret', return_value=pd.Series([3., 4.], index=self.dates)))
        values = torch.arange(12, dtype=torch.float32).reshape(1, 1, 1, -1)
        values[..., 5] = float('nan')
        for frame in ('fit', 'predict'):
            index = {'date': np.array([20240105]), 'secid': np.array([0]), 'feature': np.array(fields)}
            Save.mmap(values, self.root / frame / 'X_market.mmap', index=index)
        self.enterContext(patch.object(processor, 'start_date', return_value=20240104))
        self.assertTrue(job.market(self.book))
        with patch.object(job, 'rebuild_data_block') as rebuild:
            self.assertTrue(job.market(self.book))
            rebuild.assert_not_called()
        for frame in ('fit', 'predict'):
            block = job.DataBlock.load_preprocess('market', frame)
            np.testing.assert_array_equal(block.feature, fields)
            np.testing.assert_array_equal(block.date, self.dates)
            expected = np.array([[3., 3., 3., 0., *range(10, 18)], values.flatten().tolist()], dtype=np.float32)
            expected[:, 3] = np.log1p([0.01, -0.02])
            np.testing.assert_array_equal(block.values[0, :, 0].numpy(), expected)

    def test_malformed_axes_cannot_publish(self):
        fields = [*job.PrePro_market.RISK_FEATURES, *job.PrePro_market.INDEX_SOURCES]
        for feature, dates, secid in (
            (fields[:-1], self.dates, 0), (fields + ['unknown'], self.dates, 0),
            (fields[:-1] + fields[:1], self.dates, 0), (fields + fields[:1], self.dates, 0),
            (fields, self.dates[::-1], 0), (fields, self.dates * 2, 0), (fields, self.dates, 1),
        ):
            with self.subTest(feature=feature, dates=dates, secid=secid):
                path = self.root / 'fit/X_market.mmap'
                index = {'date': np.array(dates), 'secid': np.array([secid]), 'feature': np.array(feature)}
                Save.mmap(torch.ones((1, len(dates), 1, len(feature))), path, index=index)
                before = job.digest(path)
                with self.assertRaisesRegex(ValueError, 'market block'):
                    job._market_candidate('fit', pd.Series([1., -2.], index=self.dates))
                self.assertEqual(before, job.digest(path))
