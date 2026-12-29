"""Check effective ST lifetimes, partial rebuilds and isolated daily persistence."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.feather as feather

from src.data.update.custom.basic import BasicCustomUpdater
from src.data.update.custom.st import STHistory, STUpdater
from src.proj import Base, CALENDAR, DB, PATH
from src.proj.db.interface.db_path import DBPath

__all__ = []


class STTest(TestCase):
    def setUp(self):
        self.dates = np.array([20240104, 20240105, 20240108, 20240109, 20240110, 20240111])
        self.stocks = pd.DataFrame(dict(secid=[1, 2, 3], exchange_name=['SSE', 'SZSE', 'BSE'],
                                       list_dt=[20230101, 20240105, 20230101], delist_dt=[99991231, 20240111, 99991231]))
        self.names = pd.DataFrame([
            (1, 'ST甲', 20240104, 20240105, 20240103),
            (1, '*ST乙', 20240108, 20240108, 20240105),
            (1, '*ST丙', 20240109, 20240109, 20240108),
            (1, '丙', 20240110, 20240110, 20240109),
            (1, 'ST丙', 20240111, 99991231, 20240110),
            (2, 'G*ST丁', 20240104, 20240108, 20240104),
            (2, '退市丁', 20240109, 99991231, 20240110),
        ], columns=['secid', 'name', 'start_date', 'end_date', 'ann_date'])

    def test_consecutive_sessions_rename_reset_and_gap(self):
        history = STHistory(self.stocks, self.names, self.dates)
        table = pd.concat([history.day(int(d)) for d in self.dates])
        self.assertEqual(table.loc[table.secid == 1, 'st_days'].tolist(), [1, 2, 3, 4, 0, 1])
        second = table.loc[table.secid == 2]
        self.assertEqual(second.st_days.iloc[:2].tolist(), [1, 2])
        self.assertTrue(pd.isna(second.st.iloc[2]))
        self.assertFalse(second.st.iloc[3])
        self.assertEqual(len(second), 4)
        self.assertTrue(table.loc[table.secid == 3, ['st', 'st_days']].isna().all().all())
        with self.assertRaises(ValueError):
            history.day(20240106)

    def test_duplicates_conflicts_and_future_append(self):
        extra = self.names.iloc[[1]]
        before = STHistory(self.stocks, self.names[self.names.start_date <= 20240108], self.dates)
        after = STHistory(self.stocks, pd.concat([self.names, extra]), self.dates)
        pd.testing.assert_frame_equal(before.day(20240108), after.day(20240108))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            STHistory(self.stocks, pd.concat([self.names, extra.assign(name='乙')]), self.dates)

    def test_daily_limits_bootstrap_but_maintenance_keeps_its_range(self):
        with (patch.object(CALENDAR, 'updated', return_value=20240111),
              patch.object(CALENDAR, 'td') as td, patch.object(DB, 'dates', return_value=[]) as dates):
            td.return_value.as_int.return_value = 20231214
            STUpdater.proceed_update(20050101, 20240111, update_type=Base.UpdateType.UPDATE)
            td.assert_called_once_with(20240111, -19)
            dates.assert_called_with('trade', 'day', start=20231214, end=20240111)
            STUpdater.proceed_update(20050101, 20240111)
            dates.assert_called_with('trade', 'day', start=20050101, end=20240111)

    def test_partial_backfill_and_idempotence(self):
        self.assertIs(BasicCustomUpdater.registry['STUpdater'], STUpdater)
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'db', root))
        for src, key in [('trade', 'day'), ('exposure', 'st')]:
            path = DBPath(src, key)
            path.clear_date_cache()
            self.addCleanup(path.clear_date_cache)
        for date in self.dates:
            DB.save(pd.DataFrame({'secid': [1]}), 'trade', 'day', int(date), vb_level='never')
        DB.save(self.stocks, 'information', 'description', vb_level='never')
        DB.save(self.names, 'information', 'change_name', vb_level='never')
        self.enterContext(patch.object(CALENDAR, 'updated', return_value=20240109))
        self.enterContext(patch.object(CALENDAR, 'calendar_start', return_value=20240104))
        self.enterContext(patch.object(CALENDAR, 'range', return_value=self.dates))
        self.assertEqual(STUpdater.proceed_update(20240108, 20240109), Base.UpdateFlag.SUCCESS)
        path = DB.path('exposure', 'st', 20240108)
        self.assertEqual(feather.read_table(path).column_names, ['date', 'secid', 'st', 'st_days'])
        frame = DB.load('exposure', 'st', 20240108)
        self.assertEqual(int(frame.st_days.iloc[0]), 3)
        self.assertEqual(DB.load_pl('exposure', 'st', 20240108)['st_days'].to_list(), [3, 2, None])
        self.assertFalse(DB.path('exposure', 'st', 20240105).exists())
        self.assertEqual(STUpdater.proceed_update(20240108, 20240109), Base.UpdateFlag.SKIPPED)
        self.assertEqual(STUpdater.proceed_update(20240108, 20240109, overwrite=True), Base.UpdateFlag.SUCCESS)

    def test_rollback_loads_restored_history_only_for_published_days(self):
        from src.ops.rollback.affiliated import st_stage
        from src.ops.scheduling.rollback_control import RollbackWindow

        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'db', root))
        self.enterContext(patch.object(CALENDAR, 'range', return_value=self.dates))
        path = DBPath('exposure', 'st')
        self.addCleanup(path.clear_date_cache)
        window = RollbackWindow(20240103, 20240104, 20240111, 20240104)
        self.assertIsNone(st_stage(window))
        DB.save(pd.DataFrame({'secid': [1]}), 'exposure', 'st', 20240108, vb_level='never')
        with patch.object(STHistory, 'load', return_value=STHistory(self.stocks, self.names, self.dates)) as load:
            stage = st_stage(window)
            assert stage is not None
            self.assertEqual(stage.outputs, (DB.path('exposure', 'st', 20240108),))
            load.assert_not_called()
            stage.write()
            stage.verify()
            load.assert_called_once_with(20240108)
        self.assertEqual(DB.load('exposure', 'st', 20240108).st_days.tolist()[:2], [3, 2])
