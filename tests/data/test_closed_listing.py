"""Check reviewed closed-listing corrections at both events and the issuer boundary."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.data.util.prices.closed_listing import ClosedListingBook
from src.data.util.prices.supplement import AdjfactorBook
from src.proj import PATH

__all__ = ['ClosedListingTest']


class ClosedListingTest(unittest.TestCase):
    def setUp(self):
        self.path = PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'closed_listing.json'
        self.book = ClosedListingBook()
        self.data = json.loads(self.path.read_bytes())
        controls = [self.data['last']] + [e[k] for e in self.data['events'] for k in ('prior', 'quote')]
        self.frames = {c['date']: pd.DataFrame(dict(
            secid=[1, 600018], adjfactor=[2., np.nan], preclose=[1., c['preclose']],
            close=[1., c['close']], status=1.), index=[4, 8]) for c in controls}
        self.frames[20061026] = self.frames[20060925].assign(adjfactor=[2., 1.])

    def read(self, day: int, asof: int = 20270102):
        return self.book.read(day, asof=asof, reader=self.frames.__getitem__)

    def test_scope_and_continuity(self):
        digest = self.data.pop('digest')
        self.assertEqual(digest, sha256(json.dumps(self.data, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
        dates = self.book.dates(asof=20270102)
        self.assertEqual((len(dates), dates[0], dates[-1]), (800, 20030410, 20060925))
        self.assertEqual(dates, tuple(sorted(set(dates))))
        self.assertEqual(self.book.dates(asof=20270101), ())
        self.assertFalse(self.read(20030410, 20270101).applied)
        self.assertFalse(self.read(20030409).applied)
        self.assertFalse(self.read(20061026).applied)
        self.assertEqual(self.read(20061026).quotes.adjfactor.tolist(), [2., 1.])
        self.assertNotIn(600018, AdjfactorBook().select(20030410, asof=20270102))
        self.assertTrue(all(r['original'] is None for r in self.data['rows']))
        for row in self.data['rows']:
            expected = 20.38 / 9.99
            if row['trade_date'] >= 20050822:
                expected *= 16.62 * 1.22 / (16.62 - 1)
            self.assertAlmostEqual(row['value'], expected)
        for day in (20030410, 20050727, 20050822, 20060925):
            before = self.frames[day].copy()
            result = self.read(day)
            self.assertEqual(result.applied, (600018,))
            self.assertFalse(result.issues)
            self.assertEqual(result.quotes.adjfactor.iloc[0], 2.)
            pd.testing.assert_frame_equal(before, self.frames[day])
        with self.assertRaises(ValueError):
            self.read(20030410, 20030409)

    def test_reject_drift_or_unreviewed_edits(self):
        self.frames[20030410].loc[8, 'adjfactor'] = 1.
        self.assertEqual(self.read(20030410).issues, {600018: 'source_changed'})
        self.assertEqual(self.read(20060925).issues, {600018: 'control_20030410_source_changed'})
        self.assertTrue(pd.isna(self.read(20060925).quotes.adjfactor.iloc[1]))
        self.frames[20050822].loc[8, 'secid'] = 2
        self.assertEqual(self.read(20050822).issues, {600018: 'identity_changed'})
        self.frames[20050822].loc[8, 'secid'] = 1
        with self.assertRaises(ValueError):
            self.read(20050822)
        with TemporaryDirectory() as folder:
            path = Path(folder) / self.path.name
            self.data['rows'].pop()
            path.write_text(json.dumps(self.data))
            with self.assertRaises(ValueError):
                ClosedListingBook(path)
