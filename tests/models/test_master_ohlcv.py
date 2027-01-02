"""Check MASTER adjusted share volume and the signal-date prediction universe."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.data import DataBlock
from src.data.preprocess import PrePros
from src.proj import CALENDAR, DB
from src.res.model.data.module_data import ModuleData

__all__ = []


class MasterOhlcvTest(TestCase):
    dates = np.array([20240102, 20240103])
    fields = ['open', 'close', 'high', 'low', 'vwap', 'volume']

    def test_on_demand_price_and_volume_adjustments_preserve_traded_value(self):
        self.assertNotIn('dayohlcv', PrePros.enabled_keys())
        # A two-for-one split halves prices and doubles volume in thousands of shares.
        raw = DataBlock(
            torch.tensor([[[1., 10., 14., 8., 12., 3., 11., 7.],
                           [2., 5., 7., 4., 6., 6., 5.5, 9.]]], dtype=torch.float64),
            [10], self.dates, ['adjfactor', 'open', 'high', 'low', 'close', 'volume', 'vwap', 'turn_fl'],
        )
        with patch.object(CALENDAR, 'updated', return_value=int(self.dates[-1])):
            block = PrePros.get_processor('dayohlcv', 'fit').process_blocks({'day': raw})
        np.testing.assert_array_equal(block.feature, self.fields)
        expected = torch.tensor([10., 12., 14., 8., 11., 3000.]).expand(1, 2, 1, 6)
        torch.testing.assert_close(block.values, expected)
        torch.testing.assert_close(block.values[..., 4] * block.values[..., 5], torch.full((1, 2, 1), 33000.))

    def test_invalid_factor_volume_or_vwap_masks_the_entire_bar_only(self):
        with patch.object(CALENDAR, 'updated', return_value=int(self.dates[-1])):
            processor = PrePros.get_processor('dayohlcv', 'fit')
        columns = ['adjfactor', *self.fields]
        invalid_prices = (0., -1., torch.nan, torch.inf)
        for field, cases in (('adjfactor', (0., -1., torch.inf)), ('volume', invalid_prices), ('vwap', invalid_prices)):
            for invalid in cases:
                with self.subTest(field=field, invalid=invalid):
                    values = torch.ones(1, 2, 1, len(columns))
                    values[0, 0, 0, columns.index(field)] = invalid
                    raw = DataBlock(values, [10], self.dates, columns)
                    block = processor.process_blocks({'day': raw})
                    self.assertTrue(block.values[0, 0].isnan().all())
                    self.assertTrue(block.values[0, 1].isfinite().all())

    def test_prediction_uses_price_universe_even_without_forward_labels(self):
        stocks = np.array([10, 30])
        label = 'std_lag1_10'
        # Stock 20 has a label but no price. Stock 30 has prices but no label.
        partial = DataBlock(torch.tensor([[[0.25]], [[0.75]]]), [10, 20], self.dates[:1], [label])
        for labels in (partial, DataBlock()):
            with self.subTest(empty=not labels.initiated):
                data = ModuleData.initialize(['dayohlcv', 'market63'], [label], use_data='predict', vb_level='never')
                blocks = {
                    'dayohlcv': DataBlock(torch.ones(2, 2, 1, 6), stocks, self.dates, self.fields),
                    'market63': DataBlock(torch.ones(1, 2, 1, 63), [0], self.dates, [f'm{i}' for i in range(63)]),
                    'y': labels,
                }
                with (
                    patch.object(data, 'target_start_end', return_value=(self.dates[0], self.dates[-1])),
                    patch.object(data, 'load_one', side_effect=lambda key, **kwargs: blocks[key]),
                    patch.object(data, '_load_norms'),
                ):
                    data.load()
                np.testing.assert_array_equal(data.secid, stocks)
                np.testing.assert_array_equal(data.x['dayohlcv'].secid, stocks)
                self.assertEqual(data.x['market63'].shape, (1, 2, 1, 63))
                expected = torch.full((2, 2, 1), torch.nan)
                if labels.initiated:
                    expected[0, 0, 0] = 0.25
                torch.testing.assert_close(data.y.values.squeeze(2), expected, equal_nan=True)
                torch.testing.assert_close(data.label_coverage, torch.isfinite(expected))

    def test_available_dates_use_raw_quotes_and_intersect_market(self):
        keys = ['dayohlcv', 'market63']
        with (
            patch.object(ModuleData, '_market63_dates', return_value=self.dates),
            patch.object(DataBlock, 'min_data_date', return_value=20230103),
            patch.object(DB, 'min_date', return_value=20231229) as first,
            patch.object(DB, 'max_date', return_value=20240102) as last,
        ):
            self.assertEqual(ModuleData.min_data_date(keys), 20240102)
            self.assertEqual(ModuleData.max_data_date(keys), 20240102)
            first.assert_called_once_with('trade', 'day', use_alt=True)
            last.assert_called_once_with('trade', 'day', use_alt=True)
            last.return_value = 20240104
            self.assertEqual(ModuleData.max_data_date(keys), 20240103)
            first.return_value = 99991231
            last.return_value = 0
            self.assertIsNone(ModuleData.min_data_date(keys))
            self.assertIsNone(ModuleData.max_data_date(keys))
