"""Daily quote returns use adjacent trading dates and matched weights."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader.trade_data import INFO, TRADE, ReturnType
from src.proj import DB

__all__ = []

_TYPES: tuple[ReturnType, ...] = ('open', 'vwap', 'close', 'intraday', 'overnight')


class TradeReturnTest(unittest.TestCase):
    def setUp(self):
        # Friday to Monday, a ticker alias, a missing session for B, then a new IPO.
        self.rows = pd.DataFrame([
            (20241129, 837821, 10., 11., 2.), (20241129, 2, 20., 18., 1.),
            (20241202, 920821, 6., 7., 4.), (20241202, 2, 30., 27., np.nan),
            (20241203, 920821, 7., 8., 4.), (20241203, 3, 5., 5., 1.),
            (20241204, 2, 33., 32., 1.), (20241204, 3, 4., 5., 1.),
            (20241204, 920821, 8., 9., 4.),
        ], columns=['date', 'secid', 'open', 'vwap', 'adjfactor'])
        self.rows['secid'] = DB.secid2secid(self.rows.secid)
        self.rows = self.rows.assign(close=12., preclose=8., pctchange=50.).set_index('date')
        root = Path(self.enterContext(TemporaryDirectory()))
        for mock in (patch.object(TRADE, 'gets', side_effect=self._read),
                     patch.object(DB, 'path', side_effect=lambda src, key, day=None: root / f'{src}-{key}-{day}'),
                     patch.object(DB, 'load', side_effect=self._factor_history),
                     patch.object(INFO, 'ensure_initiation'),
                     patch.object(INFO, 'get_list_dt', return_value=pd.DataFrame(
                         {'list_dt': [20240101, 20240101, 20241205]}, index=[920821, 2, 3]))):
            mock.start()
            self.addCleanup(mock.stop)

    def _read(self, dates, data_type, field, **kwargs):
        return self.rows.loc[self.rows.index.isin(dates.dates), field]

    def _factor_history(self, source, key, day=None, **kwargs):
        if key == 'description':
            return pd.DataFrame({'secid': [2], 'list_dt': [20241129], 'delist_dt': [99991231]})
        if key == 'day':
            return self.rows.loc[[day]]
        raise AssertionError((source, key, day))

    def test_all_types_and_windows(self):
        for kind, first in zip(_TYPES, (0.2, 28 / 22 - 1, 0.5, 1., -0.25)):
            with self.subTest(kind=kind):
                frame = TRADE.get_returns(20241201, 20241204, kind, pivot=False, mask=False)
                np.testing.assert_allclose(frame.pctchange.loc[[(20241202, 920821)]].to_numpy(), first)
                self.assertTrue(frame.index.is_unique)
                if kind in ('vwap', 'open'):
                    self.assertEqual(frame.columns.tolist(), ['adjfactor', kind, 'adjp', 'pctchange'])
                    self.assertTrue(pd.isna(frame.loc[(20241204, 2), 'pctchange']))
                    self.assertTrue(pd.isna(frame.loc[(20241203, 3), 'pctchange']))
                    np.testing.assert_allclose(frame.pctchange.loc[[(20241202, 2)]].to_numpy(), .5)
                for mask in (False, True):
                    long = TRADE.get_returns(20241202, 20241204, kind, pivot=False, mask=mask)
                    wide = TRADE.get_returns(20241202, 20241204, kind, mask=mask)
                    pd.testing.assert_frame_equal(wide, long.pctchange.unstack())
                    self.assertEqual(bool(pd.isna(wide.loc[20241204, 3])), mask)
                    parts = [TRADE.get_returns(a, b, kind, pivot=False, mask=mask)
                             for a, b in [(20241202, 20241202), (20241203, 20241204)]]
                    pd.testing.assert_frame_equal(long, pd.concat(parts))

    def test_invalid_quotes_and_missing_session(self):
        for kind in ('open', 'vwap'):
            for value in (0., -1., np.nan, np.inf):
                self.rows.loc[20241202, kind] = value
                result = TRADE.get_returns(20241202, 20241203, kind, pivot=False, mask=False)
                self.assertTrue(result.pctchange.isna().all())
        self.rows = self.rows.drop(20241203)
        result = TRADE.get_returns(20241202, 20241204, 'open', pivot=False)
        self.assertTrue(result.loc[20241204].pctchange.isna().all())
        wide = TRADE.get_returns(20241204, 20241204, 'open')
        self.assertEqual(wide.shape, (1, 3))
        self.assertTrue(wide.isna().all().all())
        for pivot in (True, False):
            self.assertTrue(TRADE.get_returns(20241205, 20241205, 'open', pivot=pivot).empty)

    def test_market_matches_valid_pairs_only(self):
        index = pd.MultiIndex.from_product([[20241202, 20241203], range(6)], names=['date', 'secid'])
        weights = pd.DataFrame({'circ_mv': [1., 3., 8., 0., -1., np.inf] * 2}, index=index)
        returns = pd.DataFrame({'pctchange': [.1, .3, np.nan, .5, .6, .7] + [np.inf] * 6}, index=index)
        with (patch.object(TRADE, 'get_returns', return_value=returns),
              patch.object(TRADE, 'get_mv', return_value=weights.iloc[::-1]) as mv):
            result = TRADE.get_market_return(20241202, 20241203, 'vwap')
        mv.assert_called_once_with(20241202, 20241203, mv_type='circ_mv', prev=True, pivot=False)
        np.testing.assert_allclose(result.market, [.25, np.nan])
