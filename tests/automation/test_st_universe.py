"""Exercise the ST membership repair against isolated annual and daily stores."""
from __future__ import annotations

import json
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.ops.maintenance_jobs import st_universe as repair
from src.ops.nightly_factor_repair import Repair
from src.ops.scheduling.data_maintenance import MaintenanceYield
from src.proj import DB, PATH
from src.proj.db.io.dataframe import dfIOHandler
from src.res.universe import PreparedUniverse, StaleUniverse
from src.res.portfolio import Portfolio
from src.res.universe.universe import UniverseMembers, UniverseExclusions
from src.res.portfolio.construction import annual_store as annual

__all__ = []


class STUniverseTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'export', root / 'Export'))
        self.enterContext(patch.object(PATH, 'interim', root / 'Interim'))
        status = pd.DataFrame({'secid': [2], 'st': pd.array([pd.NA], dtype='boolean')})
        self.enterContext(patch.object(repair.INFO, 'get_data_exclusions', return_value=status))
        self.enterContext(patch.object(UniverseMembers, '_cache_universes', {}))
        self.enterContext(patch.object(UniverseExclusions, '_cache_exclusions', {}))
        self.enterContext(patch.object(UniverseExclusions, '_block_cache', {}))
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.book = Repair(self.db, lambda: None, 0, revision='st_history_v1', scoped=True)
        self.days = [20231229, 20240102]
        self.book.mark('scope', 'dates', self.days)
        self.original = pd.DataFrame(dict(secid=[1, 2, 3], st=[True, False, False], bse=False,
                                          loser=False, lowprice=False))
        for date in self.days:
            self.save_daily(date)

    def save_daily(self, date: int, name: str = 'top-1000') -> Path:
        path = DB.path('universe', name, date)
        path.parent.mkdir(exist_ok=True, parents=True)
        dfIOHandler.save_df(self.original.assign(date=date), path)
        return path

    def save_annual(self) -> Path:
        root = annual.cache_root()
        folder = root / 'generation-initial'
        folder.mkdir(parents=True)
        years = {}
        for day in self.days:
            year = str(day // 10000)
            years[year] = [day]
            dfIOHandler.save_df(self.original.assign(date=day, warnst=[False, False, True]),
                                folder / f'{year}-membership.feather')
            (folder / f'{year}-market.feather').write_bytes(b'unchanged')
        (folder / 'manifest.json').write_text(json.dumps(dict(schema=annual.SCHEMA, years=years)))
        (root / 'current').write_text(folder.name)
        return folder

    def test_exact_options(self):
        frame = self.original.assign(date=20231229, warnst=[False, True, False])
        for option, expected in [('', [1, 2, 3]), ('st', [2, 3]), ('warnst', [1, 3]), ('st_warnst', [3])]:
            members = UniverseMembers.select_members([frame], option)
            actual = Portfolio.from_dataframe(members, 'test').to_dataframe()
            self.assertEqual(actual.secid.tolist(), expected)
            self.assertEqual(actual.weight.tolist(), [1 / len(expected)] * len(expected))

    def test_resume_verify_and_preserve_other_columns_and_generations(self):
        prior = self.save_annual()
        bench = self.save_daily(self.days[-1], 'hs300')
        outside = self.save_daily(20240103)
        frozen = self.save_daily(self.days[-1], '.snapshot')
        with patch.object(self.book, 'guard', side_effect=[None, InterruptedError()]):
            with self.assertRaises(InterruptedError):
                repair.universe(self.book)
        self.assertFalse(self.book.read('complete', 'universe'))
        first = DB.path('universe', 'top-1000', self.days[0])
        stamp = first.stat().st_ino
        self.assertTrue(repair.universe(self.book))
        self.assertEqual(stamp, first.stat().st_ino)
        daily_receipt = self.book.read('daily', f'top-1000/{self.days[0]}')
        assert daily_receipt is not None
        receipt = daily_receipt['membership']
        self.assertEqual(receipt['unknown'], [2])
        self.assertEqual(receipt['entered'], [1])
        self.assertEqual(receipt['exited'], [2])
        self.assertNotIn('warnst', receipt['exclusions'])
        self.assertTrue(repair.caches(self.book))
        current, _ = annual.current(annual.cache_root())
        self.assertNotEqual(prior, current)
        for day in self.days:
            daily = pd.read_feather(DB.path('universe', 'top-1000', day))
            expected = self.original.assign(st=[False, True, False], date=day)
            pd.testing.assert_frame_equal(daily, expected)
            filename = f'{day // 10000}-membership.feather'
            members = pd.read_feather(current / filename)
            pd.testing.assert_frame_equal(members, expected.assign(warnst=[False, False, True]))
            self.assertEqual(pd.read_feather(prior / filename).st.tolist(), self.original.st.tolist())
            market = f'{day // 10000}-market.feather'
            self.assertTrue((prior / market).samefile(current / market))
        self.assertEqual(pd.read_feather(bench).st.tolist(), [False, True, False])
        for unchanged in (outside, frozen):
            self.assertEqual(pd.read_feather(unchanged).st.tolist(), self.original.st.tolist())
        self.assertTrue(repair.caches(self.book))
        self.assertEqual(annual.current(annual.cache_root())[0], current)

    def test_wrong_membership_keys_do_not_publish(self):
        prior = self.save_annual()
        self.assertTrue(repair.universe(self.book))
        day = self.days[0]
        path = prior / f'{day // 10000}-membership.feather'
        dfIOHandler.save_df(pd.read_feather(path).assign(secid=[1, 2, 4]), path)
        with self.assertRaises(AssertionError):
            repair.caches(self.book)
        self.assertEqual(annual.current(annual.cache_root())[0], prior)
        self.assertFalse(self.book.read('complete', 'caches'))

    def test_concurrent_daily_revision_blocks_annual_publication(self):
        prior = self.save_annual()
        self.assertTrue(repair.universe(self.book))
        save = dfIOHandler.save_df
        date = self.days[0]

        def race(frame, path, **kwargs):
            save(frame, path, **kwargs)
            save(self.original.assign(date=date), DB.path('universe', 'top-1000', date))

        with patch.object(dfIOHandler, 'save_df', side_effect=race):
            with self.assertRaises(MaintenanceYield):
                repair.caches(self.book)
        with self.assertRaisesRegex(ValueError, 'Daily Universe changed after verification'):
            repair.caches(self.book)
        self.assertEqual(annual.current(annual.cache_root())[0], prior)
        self.assertFalse(self.book.read('complete', 'caches'))

    def test_active_monthly_source_revision_is_not_silently_accepted(self):
        store = PreparedUniverse(PATH.interim / 'prepared_universe', 'top-1000')
        with patch.object(PreparedUniverse, 'dependencies', lambda _, dates: {str(d): 'v1' for d in dates}):
            store.prepare(self.days)
            prior, _ = store.current()
            self.assertTrue(repair.universe(self.book))
            with patch.object(PreparedUniverse, 'dependencies', lambda _, dates: {str(d): 'v2' for d in dates}):
                with self.assertRaises(StaleUniverse):
                    repair.caches(self.book)
            self.assertEqual(prior, store.current()[0])
            self.assertTrue(repair.caches(self.book))
            self.assertNotEqual(prior, store.current()[0])
            self.assertEqual(store.load(self.days, 'st').st.tolist(), [False, True, False] * 2)
