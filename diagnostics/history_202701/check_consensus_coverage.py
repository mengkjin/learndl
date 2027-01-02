"""Small dated controls for the consensus publication coverage audit."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.data import DATAVENDOR
from src.proj import DB

from diagnostics.history_202701.consensus_coverage import _grids, _read, audit, coverage, warmup_gaps

__all__ = ['ConsensusCoverageTest']


class ConsensusCoverageTest(TestCase):
    days = [20110104, 20110105, 20110106, 20110107, 20110110, 20110111, 20110112]

    def setUp(self):
        self.data = {'calendar': set(self.days), 'day_val': set(self.days)}

    def test_daily_and_five_day_anchors_plus_nonstandard_dates(self):
        self.data['etop_est'] = {self.days[0], self.days[-1]}
        self.data['roe_est'] = {self.days[3]}
        self.data['weekly/roe_est'] = {self.days[1]}
        self.data['fit'] = {self.days[2]}
        rows = coverage(self.data)
        self.assertEqual(len(rows), len(self.days) * 22)
        self.assertFalse(rows.duplicated(['factor', 'date']).any())
        self.assertNotIn('price_potential', set(rows.factor))
        etop = rows.loc[rows.factor.eq('etop_est')]
        self.assertEqual(etop.scheduled.sum(), 7)
        self.assertEqual(etop.create.sum(), 5)
        self.assertEqual(etop.daily_due.sum(), 6)
        self.assertEqual(etop.weekly_due.sum(), 2)
        roe = rows.loc[rows.factor.eq('roe_est')]
        self.assertEqual(roe.scheduled.tolist(), [1, 0, 0, 0, 0, 1, 0])
        self.assertEqual(roe.required.tolist(), [1, 1, 0, 1, 0, 1, 0])
        self.assertEqual(roe.stats_without_recalc.sum(), 1)
        self.assertEqual(roe.fit_axis.sum(), 1)
        self.assertEqual(roe.adj_before_gap.sum(), 4)

    def test_report_window_is_in_calendar_days_and_includes_first_day(self):
        rows = coverage(self.data)
        gaps = warmup_gaps(rows, 20100103)
        self.assertEqual(len(gaps), 24)
        self.assertEqual(gaps.need_from.min().strftime('%Y%m%d'), '20090713')
        self.assertTrue(warmup_gaps(rows, 20090713).empty)

    def test_previous_interior_fill_is_not_a_receipt(self):
        self.data['epg_est'] = {self.days[1], self.days[-2]}
        self.data['v4/epg_est'] = {self.days[1]}
        self.data['day_val'].remove(self.days[2])
        rows = coverage(self.data)
        epg = rows.loc[rows.factor.eq('epg_est')]
        self.assertEqual(epg.adj_before.tolist(), [0, 1, 0, 1, 1, 1, 0])
        self.assertEqual(epg.v4_manifest.sum(), 1)
        self.assertEqual(epg.missing_day_val.sum(), 1)
        self.assertEqual(epg.nightly_untracked.sum(), 2)
        self.assertEqual(epg.required.sum(), 7)

    def test_off_calendar_and_invalid_anchor(self):
        self.data['epg_est'] = {20110108}
        with self.assertRaisesRegex(ValueError, 'not in calendar'):
            coverage(self.data)
        self.data['calendar'].remove(self.days[0])
        with self.assertRaisesRegex(ValueError, 'anchor'):
            coverage(self.data)

    def test_missing_middle_date_shifts_step(self):
        self.data['calendar'].remove(self.days[2])
        with self.assertRaisesRegex(ValueError, 'Calendar mismatch'):
            coverage(self.data)

    def test_duplicate_and_invalid_file_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'inventory.csv'
            for suffix in ('calendar,20110104', 'daily/roe_est,20110230', 'day_val,20110104.0'):
                path.write_text(f'factor,date\ncalendar,20110104\n{suffix}\n')
                with self.assertRaises(ValueError):
                    _read(path)
            path.write_text('factor,date\ncalendar,20110104\nday_val,20110104\n')
            self.assertEqual(_read(path), {'calendar': {20110104}, 'day_val': {20110104}})

    def test_roster_mismatch_is_separate_from_partition_coverage(self):
        self.data['epg_est'] = {self.days[0]}
        rows = coverage(self.data)
        with (patch.object(DATAVENDOR, 'secid', return_value=[1, 2]),
              patch.object(DB, 'load', return_value=pd.DataFrame({'secid': [1, 3]}))):
            diff = _grids(rows, self.days[:1]).iloc[0]
            self.assertEqual(diff['missing'], [2])
            self.assertEqual(diff['extra'], [3])
        with self.assertRaisesRegex(ValueError, 'external inventory'):
            audit(Path('ignored.csv'), self.days)
