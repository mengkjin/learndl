"""Check effective versus raw quotes without publishing price or research data."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import DATAVENDOR, TRADE
from src.ops.maintenance_jobs import market_ticker_alias, repair_microcap, st_microcap
from src.proj import DB, Dates
from tests.calendar_fixture import historical_calendar

__all__ = []


class DirectFactorCarryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(historical_calendar())
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(DB, 'path', side_effect=lambda src, key, day=None: root / f'{src}-{key}-{day}'))
        self.rows = pd.DataFrame([
            (20241202, 920821, 10., 2.), (20241202, 600010, 9., 7.),
            (20241203, 600010, 8., 1.), (20241203, 920821, 11., np.nan),
            (20241204, 920821, 6., 4.), (20241205, 920821, 7., np.nan),
        ], columns=['date', 'secid', 'close', 'adjfactor']).set_index('date')
        self.enterContext(patch.object(DB, 'dates', side_effect=self._dates))
        self.enterContext(patch.object(DB, 'load', side_effect=self._load))
        self.enterContext(patch.object(DB, 'save', side_effect=AssertionError('unexpected write')))
        self.enterContext(patch.object(TRADE, 'get_adjprice', return_value=pd.DataFrame()))
        self.enterContext(patch.object(TRADE, 'get_trd', side_effect=self._day))
        self.enterContext(patch.object(DATAVENDOR, 'get_list_day_price', return_value=pd.DataFrame()))

    def _dates(self, source, key, **kwargs):
        return Dates(self.rows.index.unique().to_numpy()) if key == 'day' else Dates()

    def _day(self, day, fields=None):
        rows = self.rows.loc[[day]]
        return rows if fields is None else rows[fields]

    def _load(self, source, key, day=None, **kwargs):
        if key == 'description':
            return pd.DataFrame({'secid': [920821, 600010], 'list_dt': 20241202, 'delist_dt': 99991231})
        if key == 'day':
            return self._day(day).reset_index(drop=True)
        if key == 'adjprice':
            return pd.DataFrame()
        raise AssertionError((source, key, day))

    def test_complete_and_short_windows_match_without_changing_raw_views(self):
        def read(dates, data_type, fields, **kwargs):
            return self.rows.loc[self.rows.index.isin(dates.dates), fields]

        with patch.object(TRADE, 'gets', side_effect=read):
            fields = ['close', 'adjfactor']
            full = TRADE.get_quotes(20241202, 20241205, fields)
            part = TRADE.get_quotes(20241203, 20241205, fields)
            raw = TRADE.get_quotes(20241203, 20241205, fields, adj_price=False)
            direct = TRADE.get_adjfactor(20241203, 20241205)
            wide = TRADE.get_quotes(20241203, 20241205, 'close', pivot=True)
        pd.testing.assert_frame_equal(full.loc[20241203:], part)
        self.assertEqual(part.loc[(20241203, 600010), 'close'], 8.)
        self.assertEqual(part.loc[(20241203, 920821), 'close'], 22.)
        self.assertEqual(part.loc[(20241205, 920821), 'adjfactor'], 4.)
        self.assertEqual(wide.loc[20241205, 920821], 28.)
        self.assertTrue(pd.isna(wide.loc[20241204, 600010]))
        self.assertEqual(raw.loc[(20241203, 920821), 'close'], 11.)
        self.assertTrue(pd.isna(raw.loc[(20241203, 920821), 'adjfactor']))
        pd.testing.assert_frame_equal(direct, raw[['adjfactor']])

    def test_raw_fallback_honors_intermediate_changes_and_missing_endpoints(self):
        original = self.rows.copy()
        quotes = DATAVENDOR.day_quote(20241203)
        self.assertEqual(quotes.price.tolist(), [8., 22.])
        returns = TRADE.period_return(20241203, 20241205)
        assert returns is not None
        np.testing.assert_allclose(returns.ret.loc[[920821]].to_numpy(), 28 / 22 - 1)
        self.assertTrue(pd.isna(returns.loc[600010, 'ret']))
        endpoints = self.rows.loc[[20241203, 20241205]].reset_index()
        with patch.object(DB, 'loads', return_value=endpoints):
            requests = pd.DataFrame({'secid': [920821], 'start': [20241204], 'end': [20241205]})
            result = DATAVENDOR.get_miscel_ret(requests)
        self.assertAlmostEqual(result.ret.iloc[0], 28 / 22 - 1)
        pd.testing.assert_frame_equal(self.rows, original)

    def test_stored_prices_are_read_as_is_but_stale_prices_fail_checks(self):
        stale = pd.DataFrame({'secid': [920821], 'close': [7.]})
        with patch.object(TRADE, 'get_adjprice', return_value=stale), patch.object(TRADE, 'get_trd') as raw:
            self.assertEqual(DATAVENDOR.day_quote(20241205).price.iloc[0], 7.)
            raw.assert_not_called()
        carry = {}
        prices, fallback = st_microcap._endpoint(20241205, pd.Index([920821]), carry)
        self.assertEqual(prices.iloc[0], 28.)
        self.assertEqual(fallback, [920821])
        self.assertIn(str(DB.path('trade', 'day', 20241204)), carry)

        def stale_load(source, key, day=None, **kwargs):
            return stale if key == 'adjprice' else self._load(source, key, day)

        with patch.object(DB, 'load', side_effect=stale_load):
            with self.assertRaisesRegex(ValueError, 'stale adjprice'):
                repair_microcap.check_prices(20241205)
            with self.assertRaisesRegex(ValueError, 'stale adjusted close'):
                st_microcap._endpoint(20241205, pd.Index([920821]), {})

    def test_ticker_verification_uses_mapped_history_without_rewriting_raw_ids(self):
        quotes = pd.DataFrame({'secid': [837821], 'adjfactor': [np.nan],
                               **{name: [7.] for name in market_ticker_alias.PRICE_COLS}}).set_index('secid')
        with (patch.object(market_ticker_alias, '_ANCHOR', 20241205),
              patch.object(market_ticker_alias, '_read', return_value=quotes)):
            prices = market_ticker_alias._quote_prices(20241205)
        np.testing.assert_allclose(prices, 28.)
        self.assertEqual(quotes.index.tolist(), [837821])
