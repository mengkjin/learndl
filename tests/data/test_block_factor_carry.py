"""Exercise factor continuity in daily blocks, share volume and HT MASTER inputs."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data.containers.data_block import DataBlock
from src.data.preprocess.ht_master import panels
from src.data.preprocess.processors.trade import PrePro_dayohlcv, PrePro_week
from src.data.util.prices import factors
from src.res.model.analytic.ht_master.portfolio import execution

__all__ = []


class BlockFactorCarryTest(TestCase):
    def setUp(self):
        desc = pd.DataFrame({'secid': [10, 20, 30], 'list_dt': [20240102, 20240103, 20240102],
                             'delist_dt': [0, 0, 0]})
        self.enterContext(patch.object(factors.DB, 'load', return_value=desc))
        self.history = self.enterContext(patch.object(factors, '_historical_factor', return_value=3.))

    def test_security_boundaries_and_unpriced_grid(self):
        block = DataBlock(torch.tensor([
            [[2., 10.], [torch.nan, 11.], [torch.nan, 12.]],
            [[9., 10.], [torch.nan, 11.], [4., 12.]],
            [[torch.nan, torch.nan]] * 3,
        ], dtype=torch.float64), [10, 20, 30], [20240102, 20240103, 20240104], ['adjfactor', 'close'])
        raw = block.loc(feature='adjfactor').clone()
        block.adjust_price().adjust_price()
        expected = torch.tensor([[20., 22., 24.], [90., 11., 48.], [torch.nan] * 3], dtype=torch.float64)
        torch.testing.assert_close(block.values[:, :, 0, 1], expected, equal_nan=True)
        torch.testing.assert_close(block.loc(feature='adjfactor'), raw, equal_nan=True)
        self.history.assert_not_called()

    def test_sparse_dates_check_omitted_day(self):
        block = DataBlock(torch.tensor([[[2., 10.], [torch.nan, 11.]]]), [10],
                          [20240102, 20240104], ['adjfactor', 'close'])
        self.assertEqual(block.adjust_price().values[0, 1, 0, 1].item(), 33.)
        self.history.assert_called_once_with(20240103, 10)

    def test_week_carries_before_normalizing_by_first_preclose(self):
        days = [20240102, 20240103, 20240104, 20240105, 20240108]
        values = torch.tensor([[[factor, 10., 10.] for factor in (2., torch.nan, 2., torch.nan, 2.)]])
        block = DataBlock(values, [10], days, ['adjfactor', 'preclose', 'close'])
        with patch.object(factors.CALENDAR, 'updated', return_value=days[-1]):
            result = PrePro_week('fit', vb_level='never').process({'day': block})
        torch.testing.assert_close(result.values[0, -1, :, 2], torch.ones(5))
        self.history.assert_not_called()

    def test_dayohlcv_uses_same_prior_factor_for_price_and_volume(self):
        values = torch.tensor([[[torch.nan, 10., 12., 14., 8., 11., 6.]]])
        block = DataBlock(values, [10], [20240103], ['adjfactor', *PrePro_dayohlcv.columns])
        with patch.object(factors.CALENDAR, 'updated', return_value=20240103):
            result = PrePro_dayohlcv('fit', vb_level='never').process_blocks({'day': block})
        expected = torch.tensor([30., 36., 42., 24., 33., 2000.])
        torch.testing.assert_close(result.values.flatten(), expected)
        self.history.assert_called_once_with(20240102, 10)

    def test_panel_and_execution_skip_empty_halt(self):
        bars = pd.DataFrame({
            'secid': [10, 30], 'date': 20240103, 'adjfactor': np.nan, 'volume': [6., 0.],
            'amount': [66., 0.], 'turn_fl': 1., 'status': [1, 0], 'limit': 0,
            **{f: [11., np.nan] for f in ('open', 'close', 'high', 'low', 'vwap')},
        })
        with patch.object(panels, 'CALENDAR') as calendar, patch.object(panels.DB, 'loads', return_value=bars.copy()):
            calendar.range.return_value = [20240103]
            result = panels._year([20240103])
        self.assertEqual(result['close'].at[20240103, 10], 33.)
        self.assertEqual(result['volume'].at[20240103, 10], 2000.)
        self.history.assert_called_once_with(20240102, 10)
        self.history.reset_mock()
        quote = execution(bars.drop(columns='date').set_index('secid'), 20240103)
        self.assertEqual(quote.at[10, 'price'], 33.)
        self.assertFalse(quote.at[30, 'buy'])
        self.assertTrue(pd.isna(quote.at[30, 'price']))
        self.history.assert_called_once_with(20240102, 10)

    def test_explicit_factor_request_skips_legacy_raw_dump(self):
        current = DataBlock(torch.tensor([[[2., 10.]]]), [10], [20240102], ['adjfactor', 'close'])
        with (
            patch.object(DataBlock, 'load_from_db', return_value=current),
            patch.object(DataBlock, 'load_dump') as cache,
            patch.object(DataBlock, 'save_dump') as publish,
            patch('src.data.containers.data_block.FREQUENT_MIN_DATES', 1),
        ):
            fresh = DataBlock.load_raw('trade', 'day', dates=[20240102], feature=['adjfactor', 'close'])
        cache.assert_not_called()
        publish.assert_not_called()
        self.assertEqual(fresh.adjust_price().values[0, 0, 0, 1].item(), 20.)

    def test_full_quote_request_ignores_stale_cached_factor(self):
        cached = DataBlock(torch.tensor([[[1., 10.]]]), [10], [20240102], ['adjfactor', 'close'])
        current = DataBlock(torch.tensor([[[2., 10.]]]), [10], [20240102], ['adjfactor', 'close'])
        with (
            patch.object(DataBlock, 'load_from_db', return_value=current) as read,
            patch.object(DataBlock, 'load_dump', return_value=cached),
            patch.object(DataBlock, 'save_dump') as publish,
            patch('src.data.containers.data_block.FREQUENT_MIN_DATES', 1),
        ):
            fresh = DataBlock.load_raw('trade', 'day', dates=[20240102])
        read.assert_called_once()
        publish.assert_not_called()
        self.assertEqual(fresh.adjust_price().values[0, 0, 0, 1].item(), 20.)
        self.assertEqual(cached.values[0, 0, 0, 0].item(), 1.)

    def test_full_quotes_do_not_silently_use_unadjusted_prices(self):
        legacy = DataBlock(torch.tensor([[[10.]]]), [10], [20240102], ['close'])
        current = DataBlock(torch.tensor([[[2., 10.]]]), [10], [20240102], ['adjfactor', 'close'])
        with (
            patch.object(DataBlock, 'load_from_db', side_effect=[current, legacy]),
            patch.object(DataBlock, 'load_dump', return_value=legacy) as cache,
            patch('src.data.containers.data_block.FREQUENT_MIN_DATES', 1),
        ):
            fresh = DataBlock.load_raw('trade', 'day', dates=[20240102])
            self.assertEqual(fresh.adjust_price().values[0, 0, 0, 1].item(), 20.)
            with self.assertRaisesRegex(ValueError, 'adjfactor'):
                DataBlock.load_raw('trade', 'day', dates=[20240102])
        cache.assert_not_called()
