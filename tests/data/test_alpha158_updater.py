"""Check daily and historical Alpha158 publication against the original online kernel."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import torch

from src.api.pkgs.data import DataAPI
from src.ops.tasks import ScriptHeader
from src.data.preprocess import alpha158 as reader
from src.data.preprocess.alpha158 import read_alpha158_day
from src.res.derived import alpha158 as updater
from src.data.update.basic import BasicCustomUpdater
from src.data.util import DataBlock
from src.proj import Base, CALENDAR, DB, PATH
from src.proj.db.interface.db_path import DBPath
from src.shared.numeric.qlib import ALPHA158, alpha158

__all__ = []

Update = updater.Alpha158Updater


class Alpha158UpdaterTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'db', self.root))
        table = DBPath('exposure', 'alpha158')
        table.clear_date_cache()
        self.addCleanup(table.clear_date_cache)
        self.days = np.array([int(d.strftime('%Y%m%d')) for d in pd.bdate_range(end='2024-01-05', periods=68)])
        for day in self.days.tolist():
            source = DB.path('trade', 'day', day)
            source.parent.mkdir(exist_ok=True, parents=True)
            source.touch()
        self.targets = self.days[60:].tolist()
        self.enterContext(patch.object(Update, 'available_end', return_value=self.targets[-1]))
        self.enterContext(patch.object(CALENDAR, 'updated', return_value=self.targets[-1]))
        self.enterContext(patch.object(CALENDAR, 'range', side_effect=self.date_range))
        self.enterContext(patch.object(CALENDAR, 'td', side_effect=self.td))
        self.x = torch.rand((3, len(self.days), 6), generator=torch.Generator().manual_seed(42)) + 10
        self.x[1, 1] = torch.nan
        self.x[2] = 1.
        self.ids = np.array([10, 20, 30])

    def date_range(self, start, end, **kwargs):
        return self.days[(self.days >= start) & (self.days <= end)]

    def td(self, date, offset=0):
        index = np.searchsorted(self.days, date, side='right') - 1 + offset
        return SimpleNamespace(as_int=lambda: int(self.days[index]))

    def bars(self, dates, *, observe_day=None):
        return DataBlock(self.x[:, np.searchsorted(self.days, dates)], self.ids, dates, list(updater.PrePro_dayohlcv.columns))

    def test_yearly_loads_batched_parity_and_resume(self):
        self.assertIs(BasicCustomUpdater.registry['Alpha158Updater'], Update)
        path = PATH.scpt / '2_data' / '3_backfill_alpha158.py'
        header = ScriptHeader.read_from_file(path)
        self.assertFalse(header.disabled)
        self.assertEqual([p.name for p in header.get_param_inputs()], ['start', 'end', 'workers', 'batch_days', 'overwrite'])
        original = torch.get_num_threads()
        with patch.object(updater, '_load_bars', side_effect=self.bars) as load:
            count = DataAPI.backfill_alpha158(self.targets[0], workers=2, batch_days=2)
            self.assertEqual(count, 8)
            self.assertEqual(load.call_count, 2)
            self.assertEqual(load.call_args_list[0].args[0], self.days[:63].tolist())
            self.assertEqual(load.call_args_list[1].args[0], self.days[3:].tolist())
            self.assertEqual(list(Update.iter_backfill(self.targets, workers=1)), self.targets)
            self.assertEqual(load.call_count, 2)
        self.assertEqual(torch.get_num_threads(), original)
        for i, day in enumerate(self.targets):
            x = self.x[:, i:i + 61]
            ok = torch.isfinite(x).all(dim=(1, 2))
            ids, actual = read_alpha158_day(day)
            self.assertEqual(len(ids), 2 if i < 2 else 3)
            np.testing.assert_array_equal(ids, self.ids[ok.numpy()])
            torch.testing.assert_close(torch.from_numpy(actual), alpha158(x[ok])[:, 0], equal_nan=True)
            self.assertTrue(np.isnan(actual[-1, ALPHA158.index('RSQR5')]))
        self.assertFalse(DB.path('exposure', 'alpha360', self.targets[-1]).exists())

    def test_cold_daily_start_hole_repair_and_explicit_rollback(self):
        first, last = self.targets[0], self.targets[-1]
        with patch.object(updater, '_load_bars', side_effect=self.bars) as load:
            self.assertEqual(Update.proceed_update(), Base.UpdateFlag.SUCCESS)
            self.assertEqual(load.call_args.args[0], self.days[-61:].tolist())
            self.assertEqual(Update.proceed_update(), Base.UpdateFlag.SKIPPED)
            self.assertEqual(load.call_count, 1)
            DB.save(pd.DataFrame({'secid': [10]}), 'exposure', 'alpha158', last, vb_level='never')
            self.assertEqual(Update.proceed_update(), Base.UpdateFlag.SUCCESS)
            self.assertTrue(Update._complete(last))
            list(Update.iter_backfill([first]))
            self.assertEqual(Update.proceed_update(), Base.UpdateFlag.SUCCESS)
            self.assertEqual(set(DB.dates('exposure', 'alpha158')), set(self.targets))
            _, before = read_alpha158_day(last)
            self.x[0, -1, 0] += 1.
            with patch.object(CALENDAR, 'update_schedule', return_value=(last, last)), patch.object(CALENDAR, 'check_rollback_date'):
                self.assertEqual(Update.rollback(last), Base.UpdateFlag.SUCCESS)
            _, after = read_alpha158_day(last)
            self.assertNotEqual(before[0, 0], after[0, 0])
            self.assertEqual(Update.proceed_update(start=last + 1, overwrite=True), Base.UpdateFlag.SKIPPED)

    def test_interruption_between_waves_and_repair_invalid_file(self):
        original = torch.get_num_threads()
        dates = self.targets[-5:]
        published: list[int] = []

        def pause(day):
            self.assertFalse(list(self.root.rglob('*.write-lock')))
            if published:
                raise InterruptedError(day)

        with patch.object(updater, '_load_bars', side_effect=self.bars):
            with self.assertRaises(InterruptedError):
                for date in Update.iter_backfill(dates, checkpoint=pause, workers=2, batch_days=1):
                    published.append(date)
            self.assertEqual(torch.get_num_threads(), original)
            self.assertEqual(published, dates[:2])
            stable = DB.path('exposure', 'alpha158', dates[0])
            stat = stable.stat().st_mtime_ns
            DB.save(pd.DataFrame({'secid': [10]}), 'exposure', 'alpha158', dates[1], vb_level='never')
            self.assertEqual(list(Update.iter_backfill(dates, workers=1)), dates)
            self.assertEqual(stable.stat().st_mtime_ns, stat)
            self.assertTrue(all(Update._complete(day) for day in dates))

    def test_checkpoint_cannot_publish_stale_window_after_source_replacement(self):
        last = self.targets[-1]
        with patch.object(updater, '_load_bars', side_effect=self.bars) as load:
            def revise_after_loading(day):
                if load.called:
                    DB.path('trade', 'day', self.targets[-2]).write_bytes(b'revision')

            with self.assertRaisesRegex(FileNotFoundError, 'revision'):
                list(Update.iter_backfill([last], overwrite=True, checkpoint=revise_after_loading))
            self.assertFalse(DB.path('exposure', 'alpha158', last).exists())

    def test_checkpoint_checks_anchor_before_window(self):
        last = self.targets[-1]
        before = int(self.days[0])

        def bars(dates, *, observe_day):
            self.assertLess(before, dates[0])
            observe_day(before)
            return self.bars(dates)

        with patch.object(updater, '_load_bars', side_effect=bars) as load:
            def revise(day):
                if load.called:
                    DB.path('trade', 'day', before).write_bytes(b'new factor anchor')

            with self.assertRaisesRegex(FileNotFoundError, 'revision'):
                list(Update.iter_backfill([last], overwrite=True, checkpoint=revise))
            self.assertFalse(DB.path('exposure', 'alpha158', last).exists())

    def test_training_rejects_a_mixed_snapshot_during_rollback(self):
        dates = self.targets[-2:]
        with patch.object(updater, '_load_bars', side_effect=self.bars):
            list(Update.iter_backfill(dates))

        def read_and_revise(day):
            result = read_alpha158_day(day)
            if day == dates[-1]:
                with patch.object(updater, '_load_bars', side_effect=self.bars):
                    list(Update.iter_backfill(dates[:1], overwrite=True))
            return result

        with (patch.object(PATH, 'minibatch', self.root / 'batches'),
              patch.object(reader, 'read_alpha158_day', side_effect=read_and_revise),
              self.assertRaisesRegex(RuntimeError, 'changed during loading')):
            reader.load_alpha158_rows(np.array(dates))

    def test_incomplete_inputs_and_failed_write_never_report_completion(self):
        last = self.targets[-1]
        with patch.object(updater, '_load_bars', side_effect=self.bars):
            with patch.object(DB, 'save', return_value=False), self.assertRaises(OSError):
                list(Update.iter_backfill([last]))
            self.x[:, -1] = torch.nan
            with self.assertRaisesRegex(ValueError, 'No complete'):
                list(Update.iter_backfill([last]))
        self.assertFalse(DB.path('exposure', 'alpha158', last).exists())
        with self.assertRaises(ValueError):
            list(Update.iter_backfill([last], batch_days=0))
        with self.assertRaises(ValueError):
            DataAPI.backfill_alpha158(last, last + 1)

    def test_direct_source_preserves_listing_mask_and_does_not_use_raw_cache(self):
        dates = self.days[-61:].tolist()
        raw = pl.DataFrame({'secid': [10] * len(dates), 'date': dates, 'adjfactor': [2.] * len(dates),
                            **{key: [10.] * len(dates) for key in updater.PrePro_dayohlcv.columns}})
        with (patch.object(DB, 'loads_pl', return_value=raw) as read,
              patch.object(DataBlock, 'load_raw', side_effect=AssertionError),
              patch.object(DataBlock, 'mask_values', autospec=True, side_effect=lambda block, mask: block) as mask):
            actual = updater._load_bars(dates)
            self.assertEqual(mask.call_args.kwargs['mask'], {'list_dt': 91})
            torch.testing.assert_close(actual.values[0, 0, 0], torch.tensor([20.] * 5 + [5000.]))
            for broken in (raw.slice(1), raw.drop('vwap'), raw.with_columns(
                pl.when(pl.col('date') == dates[3]).then(None).otherwise(pl.col('volume')).alias('volume'),
            )):
                read.return_value = broken
                with self.assertRaises(FileNotFoundError):
                    updater._load_bars(dates)
