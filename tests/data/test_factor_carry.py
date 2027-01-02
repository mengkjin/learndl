"""Exercise point-in-time factor anchors and price receipts in a temporary quote store."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.transform.multi_kline import nday_kline
from src.data.util.prices import adjusted, factors, quality
from src.proj import DB
from tests.calendar_fixture import historical_calendar

__all__ = []


class FactorCarryTest(TestCase):
    def setUp(self):
        self.enterContext(historical_calendar())
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(DB, 'path', side_effect=self.path))
        self.enterContext(patch.object(DB, 'load', side_effect=self.load))
        self.enterContext(patch.object(DB, 'save', side_effect=AssertionError('unexpected publication')))
        self.desc = pd.DataFrame({'secid': [10, 20, 20], 'list_dt': [20240102, 20240102, 20240104],
                                  'delist_dt': [0, 20240103, 0]})
        self.desc.to_feather(self.path('information', 'description'))
        self.put(20240102, [10, 20], [2., 7.])
        self.put(20240103, [30], [8.])
        self.put(20240104, [10, 20], [np.nan, np.nan])
        self.put(20240105, [10], [np.nan])
        self.put(20240108, [10], [4.])

    def path(self, source, key, date=None):
        return self.root / f'{source}-{key}-{date}.feather'

    def load(self, source, key, date=None, **kwargs):
        table = pd.read_feather(self.path(source, key, date))
        if kwargs.get('key_column'):
            table['date'] = date
        return table

    def put(self, date, ids, values):
        pd.DataFrame({'secid': ids, 'adjfactor': values, 'volume': 1., 'amount': 10.,
                      'turn_tt': 0., 'turn_fl': 0., 'turn_fr': 0., 'pctchange': 0.,
                      **{c: 10. for c in adjusted.PRICE_COLS}}).to_feather(self.path('trade', 'day', date))

    def test_halt_relisting_sparse_unsorted_duplicate_index_and_explicit_one(self):
        rows = pd.DataFrame({'secid': [10, 20, 10, 10, 10, 10],
                             'date': [20240105, 20240104, 20240104, 20240108, 20240109, 20240110],
                             'adjfactor': [np.nan, np.nan, np.nan, 4., 1., np.nan]}, index=[0] * 6)
        seen = set()
        original = rows.copy()
        result = factors.effective_factors(rows, observe_day=seen.add)
        self.assertEqual(result.tolist(), [2., 1., 2., 4., 1., 1.])
        self.assertEqual(seen, {20240102, 20240103, 20240104, 20240109})
        pd.testing.assert_frame_equal(rows, original)
        self.assertEqual(factors.effective_factors(rows.iloc[:1]).item(), 2.)
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            factors.effective_factors(pd.concat([rows, rows]))

    def test_first_quote_no_future_and_invalid_non_null_values(self):
        frame = pd.DataFrame({'secid': [10] * 6,
                              'date': [20240102, 20240103, 20240104, 20240105, 20240108, 20240109],
                              'adjfactor': [np.nan, 3., 0., np.inf, -2., np.nan]})
        self.assertEqual(factors.effective_factors(frame).tolist(), [1., 3., 0., np.inf, -2., 3.])
        with self.assertRaisesRegex(ValueError, 'invalid adjustment factor'):
            adjusted.validate_day(self.load('trade', 'day', 20240102).assign(adjfactor=0.), 20240102)

    def test_no_partition_is_not_no_quote(self):
        self.path('trade', 'day', 20240103).unlink()
        with self.assertRaises(FileNotFoundError):
            factors.effective_factors(self.load('trade', 'day', 20240104), 20240104)

    def test_stale_price_detection_and_receipt_cover_window_anchor(self):
        raw = self.load('trade', 'day', 20240104)
        prior = self.load('trade', 'day', 20240102).drop(columns='adjfactor')
        actual = adjusted.calc_adjprice(20240104, prior)
        self.assertEqual(actual.close.tolist(), [20., 10.])
        self.assertTrue(adjusted.covers_day(actual, raw, 20240104))
        self.assertFalse(adjusted.covers_day(prior, raw, 20240104))
        deps = adjusted.dependencies(20240104)
        self.assertIn('factor_day_20240102', deps)
        self.assertIn('factor_day_20240103', deps)
        self.put(20240103, [10], [5.])
        self.assertNotEqual(deps, adjusted.dependencies(20240104))
        self.assertEqual(adjusted.calc_adjprice(20240104, prior).close.tolist(), [50., 10.])
        self.put(20240104, [10], [2.])
        self.assertEqual(adjusted.calc_adjprice(20240104, prior).secid.tolist(), [10])

    def test_window_leading_gap_and_recovery(self):
        for day in (20240109, 20240110):
            self.put(day, [10], [4.])
        row = nday_kline(20240110, 5).loc[10]
        self.assertEqual([row.open, row.low, row.high, row.close, row.vwap], [20., 20., 40., 40., 32.])
        prev = self.load('trade', 'day', 20240105).assign(date=20240105, established=True, gap_sessions=0)
        cur = prev.assign(adjfactor=2., preclose=10.)
        self.assertFalse(quality.detect(cur, prev, {}))
