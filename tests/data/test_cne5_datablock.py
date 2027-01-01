"""CNE5 partition revisions, security changes and listing boundaries."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.containers import data_block
from src.data.containers.data_block import DataBlock, raw_sources_only
from src.data.util.stock_info import INFO
from src.proj import DB, PATH
from src.proj.db.io.snapshot import ReadSnapshot

__all__ = []

_KEY = 'tushare_cne5_exp'


class ExposureBlockTest(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'db', root / 'db'))
        self.enterContext(patch.object(PATH, 'datablock', root / 'blocks'))
        self.enterContext(patch.object(data_block, 'FREQUENT_MIN_DATES', 1))
        self.addCleanup(DB.DBPath('models', _KEY).clear_date_cache)

    def test_same_dates_republished_and_old_dump_untouched(self):
        days = [20250930, 20251009]
        legacy = DataBlock(np.zeros((2, 2, 2)), [837821, 920821], days, ['size', 'electronic'])
        legacy.set_flags(category='raw', db_src='models', db_key=_KEY).save_dump()
        old = pd.DataFrame({'secid': [837821], 'size': [2.], 'electronic': [1.]})
        DB.save(old, 'models', _KEY, days[0], vb_level='never')
        DB.save(old.assign(secid=920821, size=3.), 'models', _KEY, days[1], vb_level='never')
        args = ['electronic', 'size']
        with patch.object(DataBlock, 'save_dump', side_effect=AssertionError):
            first = DataBlock.load_raw('models', _KEY, dates=days, feature=args)
            self.assertEqual(first.secid.tolist(), [920821])
            self.assertEqual(first.feature.tolist(), args)
            self.assertEqual(first.values.flatten().tolist(), [1., 2., 1., 3.])
            DB.save(old.assign(electronic=0., size=4.), 'models', _KEY, days[0], vb_level='never')
            current = DataBlock.load_raw('models', _KEY, dates=days, feature=args)
            self.assertEqual(current.values.flatten().tolist(), [0., 4., 1., 3.])
            with raw_sources_only():
                direct = DataBlock.load_raw('models', _KEY, dates=days, feature=args)
            np.testing.assert_array_equal(current.values, direct.values)
        cached = DataBlock.load_dump(category='raw', db_src='models', db_key=_KEY)
        np.testing.assert_array_equal(cached.values, legacy.values)

    def test_mask_uses_mapped_id_and_excludes_delisting_day(self):
        desc = pd.DataFrame({'secid': [18, 600680, 920821],
                             'list_dt': [19920616, 19931018, 20220706],
                             'delist_dt': [20200107, 20190523, 99991231]})
        dates = [20190522, 20190523, 20221005, 20221010]
        for day in dates:
            DB.save(pd.DataFrame({'secid': [18, 600680, 837821], 'electronic': [0., 0., 1.]}),
                    'models', _KEY, day, vb_level='never')
        with (
            patch.object(INFO, 'get_desc', return_value=desc),
            patch.object(data_block.CALENDAR, 'offset', return_value=np.array([19920915, 19940117, 20221005])) as offset,
        ):
            result = DataBlock.load_raw('models', _KEY, dates=dates, feature=['electronic'])
            result.mask_values({'list_dt': 91})
        self.assertEqual(offset.call_args.kwargs, {'offset': 91, 'type': 'cd'})
        np.testing.assert_array_equal(offset.call_args.args[0], desc.list_dt)
        self.assertEqual(result.secid.tolist(), [18, 600680, 920821])
        np.testing.assert_allclose(result.values[:, :, 0, 0], [
            [0., 0., np.nan, np.nan], [0., np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan, 1.]])
        self.assertFalse(DataBlock.path_raw('models', _KEY).exists())

    def test_process_cache_reloads_same_day_replacement_and_removals(self):
        first, second = 20250930, 20251009
        original = pd.DataFrame({'secid': [7, 837821], 'size': [1., 2.]})
        DB.save(original, 'models', _KEY, first, vb_level='never')
        DB.save(original.assign(secid=[7, 920821]), 'models', _KEY, second, vb_level='never')
        cached = DataBlock().extend_to('models', _KEY, dates=[first])
        cached.extend_to('models', _KEY, dates=[first, second])
        with patch.object(DB, 'loads_pl', side_effect=AssertionError):
            self.assertIs(cached.extend_to('models', _KEY, dates=[second]), cached)
        DB.save(original.head(1).assign(size=4.), 'models', _KEY, first, vb_level='never')
        refreshed = cached.extend_to('models', _KEY, dates=[first], inplace=False)
        np.testing.assert_allclose(refreshed.values[:, :, 0, 0], [[4., 1.], [np.nan, 2.]])
        self.assertEqual(cached.values[1, 0, 0, 0].item(), 2.)
        DB.path('models', _KEY, second).unlink()
        self.assertIs(cached.extend_to('models', _KEY, dates=[first, second]), cached)
        self.assertEqual(cached.secid.tolist(), [7])
        np.testing.assert_allclose(cached.values.flatten(), [4., np.nan])

    def test_process_cache_tracks_active_snapshot_across_republication(self):
        day = 20251009
        original = pd.DataFrame({'secid': [7], 'size': [2.]})
        DB.save(original, 'models', _KEY, day, vb_level='never')
        snapshot = ReadSnapshot(PATH.db.parent / 'snapshot', PATH.db)
        self.addCleanup(snapshot.close)
        with snapshot.activate():
            snapshot.resolve(DB.path('models', _KEY, day))
        DB.save(original.assign(size=4.), 'models', _KEY, day, vb_level='never')
        with snapshot.activate():
            cached = DataBlock().extend_to('models', _KEY, dates=[day])
            self.assertEqual(cached.values.item(), 2.)
        self.assertEqual(cached.extend_to('models', _KEY, dates=[day]).values.item(), 4.)
        with snapshot.activate():
            self.assertEqual(cached.extend_to('models', _KEY, dates=[day]).values.item(), 2.)

    def test_process_cache_expands_fields_on_existing_dates(self):
        day = 20251009
        DB.save(pd.DataFrame({'secid': [920821], 'size': [2.], 'electronic': [1.]}),
                'models', _KEY, day, vb_level='never')
        cache = DataBlock().extend_to('models', _KEY, dates=[day], feature=['size'])
        cache.extend_to('models', _KEY, dates=[day], feature=['electronic'])
        self.assertEqual(cache.feature.tolist(), ['size', 'electronic'])
        self.assertEqual(cache.values.flatten().tolist(), [2., 1.])

    def test_conflicting_rows_after_mapping_rejected(self):
        day = 20251009
        DB.save(pd.DataFrame({'secid': [837821, 920821], 'size': [2., 3.]}),
                'models', _KEY, day, vb_level='never')
        with self.assertRaisesRegex(ValueError, 'conflicting values'):
            DataBlock.load_raw('models', _KEY, dates=[day])
