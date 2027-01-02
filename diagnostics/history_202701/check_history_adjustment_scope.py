"""History inventory tests with disposable publication records and a fixed trading calendar."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from src.data.util.prices.supplement import AdjfactorBook
from src.proj import PATH
from diagnostics.history_202701.history_adjustment_scope import audit, windows

__all__ = []


class AdjustmentScopeTest(TestCase):
    def test_windows_use_sessions_not_calendar_days(self):
        days = [20240429, 20240430, 20240506, 20240507]
        self.assertEqual(windows(days, {20240430}, 2, 20240501), {20240506})
        self.assertEqual(windows(days, {20240507}, 20, 20240501), {20240507})
        with self.assertRaises(ValueError):
            windows(days, {20240501}, 2, 20240501)

    def test_visible_and_already_published(self):
        book = AdjfactorBook(PATH.resource / 'default_data/audit/adjfactor/20270102/records.json')
        days = book.dates(asof=20270101)
        obs = next(iter(book.select(days[0], asof=20270101).values()))
        with TemporaryDirectory() as folder, patch.object(PATH, 'rslt_custom', Path(folder)):
            p = Path(folder)
            with ZipFile(p / 'p.zip', 'w') as f:
                f.writestr('day.csv', 'day,sid,raw,adjfactor,fresh\n'
                           f'{obs.date},{obs.secid},{obs.raw},{obs.original},{obs.value}\n')
            (p / 'd.csv').write_text('date\n' + '\n'.join(map(str, sorted({*days, 20261231}))))
            (p / 'k.csv').write_text('window,date\n')
            out = audit(p / 'p.zip', p / 'd.csv', p / 'k.csv', 20270101)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['overlap'], {'overlap_equal': 1, 'verify_source': 172})
            self.assertEqual(summary['touched'], 173)
