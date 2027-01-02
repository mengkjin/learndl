"""Check reviewed closed-listing corrections at both events and the issuer boundary."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.util.prices import factors
from src.data.util.prices.closed_listing import ClosedListingBook
from src.data.util.prices.supplement import AdjfactorBook
from src.proj import PATH
from tests.calendar_fixture import historical_calendar

__all__ = ['ClosedListingTest']


class ClosedListingTest(unittest.TestCase):
    def setUp(self):
        self.path = PATH.resource / 'default_data/audit/adjfactor/20270102/closed_listing.json'
        self.book = ClosedListingBook(self.path)
        self.data = json.loads(self.path.read_bytes())
        controls = [self.data['last']] + [e[k] for e in self.data['events'] for k in ('prior', 'quote')]
        self.frames = {c['date']: pd.DataFrame(dict(
            secid=[1, 600018], adjfactor=[2., np.nan], preclose=[1., c['preclose']],
            close=[1., c['close']], status=1.), index=[4, 8]) for c in controls}
        self.frames[20061026] = self.frames[20060925].assign(adjfactor=[2., 1.])

    def read(self, day: int, asof: int = 20270102):
        return self.book.read(day, asof=asof, reader=self.frames.__getitem__)

    def test_active_anchor_retains_all_physical_checks(self):
        book = ClosedListingBook()
        self.assertEqual(book.dates(asof=20270101), ())
        self.assertEqual(book.dates(asof=20270102), (20030410,))
        self.assertEqual(book.coverage(asof=20270103), self.book.coverage(asof=20270103))
        for day in (20030410, 20050822, 20060925):
            actual = book.read(day, asof=20270103, reader=self.frames.__getitem__)
            self.assertEqual(actual.applied, self.read(day, 20270103).applied)
            pd.testing.assert_frame_equal(actual.quotes, self.read(day, 20270103).quotes)
        self.frames[20050822].loc[8, 'adjfactor'] = 1.
        self.assertEqual(book.read(20030410, asof=20270103, reader=self.frames.__getitem__).issues,
                         {600018: 'control_20050822_source_changed'})

    def test_scope_and_continuity(self):
        digest = self.data.pop('digest')
        self.assertEqual(digest, sha256(json.dumps(self.data, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
        dates = self.book.dates(asof=20270102)
        self.assertEqual(dates, (20030410, 20050822))
        covered = self.book.coverage(asof=20270102)
        self.assertEqual((len(covered), covered[0], covered[-1]), (800, 20030410, 20060925))
        self.assertEqual(self.book.dates(asof=20270103), (20030410,))
        self.assertEqual(self.book.coverage(asof=20270103), covered)
        self.assertEqual(self.read(20030410, 20270103).applied, (600018,))
        withdrawn = self.read(20050822, 20270103)
        self.assertFalse(withdrawn.applied)
        self.assertTrue(pd.isna(withdrawn.quotes.adjfactor.iloc[1]))
        self.assertEqual(self.book.coverage(asof=20270101), ())
        self.assertEqual(dates, tuple(sorted(set(dates))))
        self.assertEqual(self.book.dates(asof=20270101), ())
        self.assertFalse(self.read(20030410, 20270101).applied)
        self.assertFalse(self.read(20030409).applied)
        self.assertFalse(self.read(20061026).applied)
        self.assertEqual(self.read(20061026).quotes.adjfactor.tolist(), [2., 1.])
        self.assertNotIn(600018, AdjfactorBook().select(20030410, asof=20270102))
        self.assertNotIn('rows', self.data)
        self.assertAlmostEqual(self.read(20030410).quotes.adjfactor.iloc[1], 20.38 / 9.99)
        self.assertAlmostEqual(self.read(20050822).quotes.adjfactor.iloc[1], 20.38 / 9.99 * 16.62 * 1.22 / 15.62)
        for day in (20050727, 20060925):
            self.book.check_carry(day, self.frames[day])
            self.assertFalse(self.read(day).applied)
            self.assertTrue(pd.isna(self.read(day).quotes.adjfactor.iloc[1]))
        for day in dates:
            before = self.frames[day].copy()
            result = self.read(day)
            self.assertEqual(result.applied, (600018,))
            self.assertFalse(result.issues)
            self.assertEqual(result.quotes.adjfactor.iloc[0], 2.)
            pd.testing.assert_frame_equal(before, self.frames[day])
        with self.assertRaises(ValueError):
            self.read(20030410, 20030409)

    def test_carry_gap_and_listing_controls(self):
        desc = pd.DataFrame(dict(secid=[600018, 600018], list_dt=[20000719, 20061026],
                                 delist_dt=[20061020, 99991231]))
        self.book.check_listing(desc)
        anchors = {day: self.read(day).quotes.adjfactor.iloc[1] for day in self.book.dates(asof=20270102)}
        dates = [*self.book.coverage(asof=20270102), 20061026]
        shadow = pd.DataFrame(dict(date=dates, secid=600018, adjfactor=[anchors.get(d, np.nan) for d in dates]))
        with (historical_calendar(), patch.object(factors.DB, 'load', return_value=desc),
              patch.object(factors, '_historical_factor', return_value=None)):
            values = factors.effective_factors(shadow)
            shadow.loc[shadow.date.eq(20050822), 'adjfactor'] = np.nan
            carried = factors.effective_factors(shadow)
        self.assertEqual(carried.tolist(), [anchors[20030410]] * 800 + [1.])
        self.assertEqual(values.tolist(), [anchors[20030410]] * 540 + [anchors[20050822]] * 260 + [1.])
        with self.assertRaisesRegex(ValueError, 'listing boundary'):
            self.book.check_listing(desc.iloc[:1])
        with self.assertRaisesRegex(ValueError, 'carry gap'):
            self.book.check_carry(20050801, self.frames[20050727])
        with self.assertRaisesRegex(ValueError, 'source_changed'):
            self.book.check_carry(20050727, self.frames[20050727].assign(adjfactor=1.))
        self.book.check_carry(20061026, self.frames[20061026])

    def test_reject_drift_or_unreviewed_edits(self):
        self.frames[20030410].loc[8, 'adjfactor'] = 1.
        self.assertEqual(self.read(20030410).issues, {600018: 'source_changed'})
        self.assertEqual(self.read(20050822).issues, {600018: 'control_20030410_source_changed'})
        self.assertTrue(pd.isna(self.read(20060925).quotes.adjfactor.iloc[1]))
        self.frames[20050822].loc[8, 'secid'] = 2
        self.assertEqual(self.read(20050822).issues, {600018: 'identity_changed'})
        self.frames[20050822].loc[8, 'secid'] = 1
        with self.assertRaises(ValueError):
            self.read(20050822)
        with TemporaryDirectory() as folder:
            path = Path(folder) / self.path.name
            self.data['events'].pop()
            path.write_text(json.dumps(self.data))
            with self.assertRaises(ValueError):
                ClosedListingBook(path)
