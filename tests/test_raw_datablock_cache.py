"""Regression coverage for cold and incremental raw quote caches."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import polars as pl

from src.data.util.classes import data_block
from src.data.util.classes.data_block import DataBlock


class RawQuoteCacheTest(TestCase):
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
                DataBlock.load_raw('trade', 'day', dates=[day1, day2])
                cached = DataBlock.load_raw('trade', 'day', dates=[day1, day2])
                self.assertEqual(read.call_count, 2)
                self.assertEqual(list(read.call_args.kwargs['dates']), [day2])
                self.assertEqual(cached.date.tolist(), [day1, day2])
                self.assertEqual(set(cached.feature), {'close', 'open', 'extra'})
                self.assertEqual(cached.loc(feature=['open']).flatten().tolist(), [7., 8.])
