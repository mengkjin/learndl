"""Regression coverage for cold and incremental raw quote caches."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

from src.data.containers import data_block
from src.data.containers.data_block import DataBlock
from src.res.derived import week_rank_loser

__all__ = []


class RawQuoteCacheTest(TestCase):
    def test_daily_week_rank_update_with_cold_quote_cache(self):
        dates = pd.bdate_range(end='2026-12-04', periods=501).strftime('%Y%m%d').to_numpy(dtype=int)
        day = int(dates[-1])
        prices = np.arange(1, len(dates) + 1, dtype=float)
        quotes = pl.DataFrame({
            'secid': np.repeat([10, 20], len(dates)), 'date': np.tile(dates, 2),
            'adjfactor': np.ones(len(dates) * 2),
            'close': np.concatenate([prices, prices[::-1]]), 'vwap': np.tile(prices, 2),
        })
        vendor = week_rank_loser.DATAVENDOR
        with (
            TemporaryDirectory() as directory,
            patch.object(data_block, 'PATH', SimpleNamespace(datablock=Path(directory))),
            patch.object(week_rank_loser.CALENDAR, 'range', return_value=dates),
            patch.object(week_rank_loser.CALENDAR, 'update_to', return_value=day),
            patch.object(vendor, 'blocks_cache', {}),
            patch.object(vendor, 'get_list_day_price', return_value=pd.DataFrame(columns=['adj_list_price'])),
            patch.object(data_block.DB, 'loads_pl', return_value=quotes) as read,
            patch.object(week_rank_loser.DB, 'save') as save,
        ):
            week_rank_loser.WeekRankLoserUpdater.update_one(day)
            read.assert_called_once()
            result, source, key, saved_day = save.call_args.args
            self.assertEqual((source, key, saved_day), ('exposure', 'week_rank_loser', day))
            self.assertEqual(result.secid.tolist(), [10, 20])
            self.assertTrue(result.valid_weeks.all())
            self.assertFalse(DataBlock.path_raw('trade', 'day').exists())

    def test_cold_cache_then_extend_and_reload(self):
        day1, day2 = 20240102, 20240103
        first = pl.DataFrame({'secid': [10], 'date': [day1], 'close': [8.], 'open': [7.]})
        second = pl.DataFrame({'secid': [10], 'date': [day2], 'close': [9.], 'open': [8.], 'extra': [1.]})
        for threshold in (1, 2):
            with (
                self.subTest(threshold=threshold),
                TemporaryDirectory() as directory,
                patch.object(data_block, 'PATH', SimpleNamespace(datablock=Path(directory))),
                patch.object(data_block, 'FREQUENT_MIN_DATES', threshold),
                patch.object(data_block.DB, 'loads_pl', side_effect=[first, second]) as read,
            ):
                subset = DataBlock.load_raw('trade', 'day', dates=[day1], feature=['close'])
                self.assertEqual(subset.feature.tolist(), ['close'])
                DataBlock.load_raw('trade', 'day', dates=[day1, day2], feature=['close', 'open', 'extra'])
                cached = DataBlock.load_raw('trade', 'day', dates=[day1, day2], feature=['close', 'open', 'extra'])
                self.assertEqual(read.call_count, 2)
                self.assertEqual(list(read.call_args.kwargs['dates']), [day2])
                self.assertEqual(cached.date.tolist(), [day1, day2])
                self.assertEqual(set(cached.feature), {'close', 'open', 'extra'})
                self.assertEqual(cached.loc(feature=['open']).flatten().tolist(), [7., 8.])
