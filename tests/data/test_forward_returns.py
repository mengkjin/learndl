"""Verify Torch compounding against independent price and daily-return references."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data import DATAVENDOR as vendor, DataBlock
from src.proj import CALENDAR

__all__ = []


class ForwardReturnsTest(TestCase):
    def setUp(self):
        self.days = CALENDAR.range(20241101, 20250117, until_today=False)
        self.ids = np.array([7, 9, 11, 13])
        self.enterContext(patch.object(CALENDAR, 'updated', return_value=int(self.days[-1])))
        self.enterContext(patch.object(CALENDAR, 'update_to', return_value=int(self.days[-1])))
        self.enterContext(patch.object(vendor, 'blocks_cache', {}))

    def test_simple_daily_compounding_and_immature_tail(self):
        rng = np.random.default_rng(12)
        r = rng.uniform(-.25, .2, (4, len(self.days), 1, 2))
        r[1, 15, 0, 1] = np.nan
        r[2, 18, 0, 0] = -1
        daily = DataBlock(torch.tensor(r), self.ids, self.days, ['close', 'vwap'])
        sample = [10, 13, 16, len(self.days) - 2, len(self.days) - 1]
        omitted = 14
        sparse = daily.align_date(np.delete(self.days, omitted))
        r[:, omitted] = np.nan
        with patch.object(vendor, 'get_returns_block', return_value=sparse):
            for col, kind in enumerate(('close', 'vwap')):
                for n in (1, 3, 5, 10, 20):
                    for lag in (1, 2, 4):
                        block = vendor.nday_fut_ret(self.ids, self.days[sample], n, lag, kind)
                        np.testing.assert_array_equal(block.date, self.days[sample])
                        np.testing.assert_array_equal(block.feature, ['ret'])
                        expected = np.full((4, len(sample)), np.nan)
                        for j, i in enumerate(sample):
                            if i + lag + n > len(self.days):
                                continue
                            gross = np.ones(4)
                            for t in range(i + lag, i + lag + n):
                                gross *= 1 + r[:, t, 0, col]
                            expected[:, j] = gross - 1
                        np.testing.assert_allclose(block.values[:, :, 0, 0].numpy(), expected, atol=1e-12)
            for n in (1, 10, 20):
                late = vendor.nday_fut_ret(self.ids, self.days[-1:], n)
                self.assertEqual(late.values.shape, (4, 1, 1, 1))
                self.assertTrue(late.values.isnan().all())
            with self.assertRaises(ValueError):
                vendor.nday_fut_ret(self.ids, self.days[:1], 0)
            with self.assertRaises(AssertionError):
                vendor.nday_fut_ret(self.ids, self.days[:1], 1, 0)

    def test_adjusted_endpoints_listing_halt_and_terminal_carry(self):
        prices = np.arange(1., len(self.days) + 1)[None, :, None, None] ** np.array([1., 1.5])
        prices = np.repeat(prices, len(self.ids), axis=0)
        prices[1, :12] = np.nan  # IPO at offset 12
        prices[2, 13:16] = np.nan  # halt, then resume
        prices[3, 16:] = np.nan  # no next quote, existing daily block carries the price
        quotes = DataBlock(torch.tensor(prices), self.ids, self.days, ['close', 'vwap'])
        listing = pd.DataFrame({'list_dt': [self.days[12]], 'adj_list_price': [10.]}, index=[9])
        carried = pd.DataFrame(prices.reshape(4, -1, 2)[:, :, 0]).T.ffill().T.to_numpy()
        with (patch.object(vendor, 'get_quotes_block', return_value=quotes),
              patch.object(vendor, 'get_list_day_price', return_value=listing)):
            for col, kind in enumerate(('close', 'vwap')):
                endpoints = carried ** (1 if col == 0 else 1.5)
                for n in (1, 3, 5, 10, 20):
                    for lag in (1, 2, 4):
                        starts = np.array([10, 11, 12, 14, 17]) + lag - 1
                        denom = endpoints[:, starts].copy()
                        if kind == 'close':
                            denom[1, starts == 11] = 10.
                        expected = endpoints[:, starts + n] / denom - 1
                        result = vendor.nday_fut_ret(self.ids, self.days[starts - lag + 1], n, lag, kind)
                        np.testing.assert_allclose(result.values[:, :, 0, 0].numpy(), expected, atol=1e-12)
            # Default ten daily changes at T+2..T+11.
            block = vendor.nday_fut_ret(np.array([7, 99]), self.days[10:11])
            np.testing.assert_allclose(block.values.flatten().numpy(), [22 / 12 - 1, np.nan])
