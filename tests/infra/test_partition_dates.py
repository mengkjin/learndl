"""Check that business partition scans ignore backups and foreign files."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.data.update.hfm.jsfetcher import JSFetcher
from src.proj.db.basic.parse_date import flat_dates
from src.proj.db.interface.db_path import DBPath, paths
from src.proj.db.interface.read_and_write import load, load_pl, loads

__all__ = []


class PartitionDatesTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(DBPath, 'Parent', side_effect=lambda _src, key: self.root / key))

    def _file(self, relative: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_database_enumerates_exact_partitions_and_ignores_backup_dates(self):
        first = self._file('cashflow/2024/cashflow.20241231.feather')
        latest = self._file('cashflow/2025/cashflow.20250630.feather')
        for name in ('cashflow/2025/.filing_history/cashflow.20250630/digest.34391125.feather',
                     'cashflow/2025/.filing_history/cashflow.20250630/cashflow.20250930.feather',
                     'cashflow/2025/.cashflow.20250930.feather', 'cashflow/2025/cashflow.20251231.json',
                     'cashflow/2025/another.20251231.feather', 'cashflow/2025/cashflow.20250230.feather',
                     'cashflow/2025/cashflow.20261231.feather', 'cashflow/2026/readme.txt',
                     'cashflow/.2027/cashflow.20271231.feather', 'cashflow/foo/cashflow.20281231.feather'):
            self._file(name)
        (self.root / 'cashflow/2025/cashflow.20250831.feather').mkdir()

        table = DBPath('financial', 'cashflow')
        self.assertEqual(list(table.dates()), [20241231, 20250630])
        self.assertEqual(list(table.dates(year=2025)), [20250630])
        self.assertEqual(table.get_paths(year=2025), {20250630: latest})
        self.assertEqual(paths('financial', 'cashflow', year=2024), [first])
        self.assertEqual(paths('financial', 'cashflow', year=2026), [])
        self.assertEqual(list(table.dates(start=20250101)), [20250630])
        self.assertEqual(list(table.dates(end=20250101)), [20241231])
        self.assertEqual(sorted(table.years()), [2024, 2025])
        self.assertEqual(table.min_date(cache=False), 20241231)
        self.assertEqual(table.max_date(cache=False), 20250630)
        table.clear_date_cache()
        self.assertEqual(table.date_closest(20251231), 20250630)
        self.assertEqual(table.get_paths(dates=[20251231], closest=True), {20250630: latest})
        self.assertEqual(table.get_paths(start=20240101, end=20251231), {20241231: first, 20250630: latest})

    def test_flat_source_accepts_only_declared_csv_names(self):
        for name in ('flat/model_20240229.csv', 'flat/model_20240230.csv', 'flat/backup_20250101.csv',
                     'flat/model_20240101.txt', 'flat/.model_20240201.csv',
                     'flat/.archive/model_20240301.csv', 'flat/nested/model_20240302.csv'):
            self._file(name)
        self.assertEqual(list(flat_dates(self.root / 'flat', prefix='model_', suffix='.csv')), [20240229])
        self.assertEqual(list(flat_dates(self.root / 'flat/.archive', prefix='model_', suffix='.csv')), [])

    def test_discovery_ignores_linked_years_and_linked_partitions(self):
        real = self._file('cashflow/2025/cashflow.20250630.feather')
        external = self._file('outside/2026/cashflow.20260331.feather')
        pd.DataFrame({'secid': [1]}).to_feather(real)
        pd.DataFrame({'secid': [2]}).to_feather(external)
        (real.parent / 'cashflow.20250930.feather').symlink_to(external)
        (real.parent.parent / '2026').symlink_to(external.parent, target_is_directory=True)
        table = DBPath('financial', 'cashflow')
        self.assertEqual(list(table.dates()), [20250630])
        self.assertEqual(list(table.dates(year=2026)), [])
        self.assertEqual(table.years(), [2025])
        self.assertEqual(paths('financial', 'cashflow', dates=[20250930, 20260331]), [])
        for date in (20250930, 20260331):
            with self.subTest(date=date):
                self.assertIsNone(table.existing_path(date))
                self.assertEqual(table.path(date, closest=True), real)
                self.assertEqual(table.get_paths(dates=[date], closest=True), {20250630: real})
                self.assertTrue(load('financial', 'cashflow', date).empty)
                self.assertTrue(load_pl('financial', 'cashflow', date).is_empty())
                with self.assertRaises(FileNotFoundError):
                    load('financial', 'cashflow', date, missing_ok=False)
                self.assertEqual(load('financial', 'cashflow', date, closest=True)['secid'].tolist(), [1])
                self.assertEqual(load_pl('financial', 'cashflow', date, closest=True)['secid'].to_list(), [1])
                self.assertEqual(loads('financial', 'cashflow', [date], closest=True)['secid'].tolist(), [1])

    def test_js_specific_risk_enumerates_the_reader_format(self):
        directory = '6_risk_model/C_specific_risk/jm2018_model'
        self._file(f'{directory}/jm2018_model_20250630.Rdata')
        self._file(f'{directory}/jm2018_model_20250930.csv')
        with patch('src.data.update.hfm.jsfetcher.Path', return_value=self.root):
            dates = JSFetcher.R_source_dates('models', 'risk_spec')
        self.assertEqual(list(dates), [20250630])
