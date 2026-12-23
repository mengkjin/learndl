"""Coverage, point-in-time discipline and numerical contracts for the HTM panels."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import torch

from src.data.preprocess.ht_master.flow import money_flow
from src.data.preprocess.ht_master.fundamental import revisions
from src.data.preprocess.ht_master.panels import clean, partial_alpha
from src.data.preprocess.special_dataset import SpecialDataSet
from src.proj import CALENDAR, Const, DB
from src.shared.numeric.ht_master import BANDS, FLOW, SIDES
from src.shared.numeric.qlib import alpha158

__all__ = []


class HTMDataTest(unittest.TestCase):
    def test_minute_and_flow_units(self):
        raw = pd.DataFrame({f'{side}_{band}_{unit}': [2 if side == 'buy' else 1]
                            for side in SIDES for band in BANDS for unit in ('vol', 'amount')})
        raw['net_mf_amount'] = raw['net_mf_vol'] = 4.
        cap = pd.DataFrame({'float_share': [2000.], 'circ_mv': [200000.]})
        day = pd.DataFrame({'volume': [2.], 'amount': [200.]})
        minute = pl.DataFrame({'secid': [0,0], 'minute': [0,239], 'open': [10.,11.],
                               'close': [11.,10.], 'amount': [12000.,10000.], 'volume': [1100.,1000.]})
        frame = money_flow(raw, cap, minute, day)
        self.assertEqual(tuple(frame.columns), FLOW)
        self.assertEqual(frame.shape[1], 93)
        self.assertAlmostEqual(frame.net_lg_vol.iloc[0], 100.)
        self.assertAlmostEqual(frame.net_lg_amount_float.iloc[0], .05)
        self.assertAlmostEqual(frame.active_day_vol_share.iloc[0], .2)
        self.assertEqual(frame.large_open_amount.iloc[0], 12000.)
        self.assertEqual(frame.active_close_amount.iloc[0], -10000.)
        self.assertEqual(frame.large_close_amount.iloc[0], 0.)
        self.assertAlmostEqual(frame.filter(like='_mix').sum(axis=1).iloc[0], 1.)
        missing = money_flow(raw, cap, pl.DataFrame(), day)
        self.assertEqual(int(missing.isna().sum().sum()), 24)
        self.assertEqual(missing.large_day_amount.iloc[0], 20000.)

    def test_partial_alpha(self):
        bars = torch.rand(3, 61, 6) + 1
        expected = alpha158(bars)[:, 0]
        bars[1, :-6] = torch.nan
        bars[2, :-1] = torch.nan
        values = partial_alpha(bars)
        torch.testing.assert_close(values[0], expected[0], equal_nan=True)
        torch.testing.assert_close(values[1,13::5], expected[1,13::5], equal_nan=True)
        self.assertTrue(values[1,14::5].isnan().all())
        self.assertTrue(values[2,13:].isnan().all())
        torch.testing.assert_close(values[2,:13], expected[2,:13])

    def test_neutralization_preserves_missing(self):
        risk = pd.DataFrame(0., index=range(10), columns=list(Const.Factor.RISK.indus))
        risk.iloc[:5,0] = 1.
        risk.iloc[5:,1] = 1.
        risk['size'] = np.arange(10)
        raw = pd.DataFrame({'obs': np.arange(10.)**2, 'missing': np.nan})
        raw.loc[2,'obs'] = np.nan
        scores = clean(raw, risk)
        self.assertTrue(scores.isna().equals(raw.isna()))
        self.assertAlmostEqual(scores.obs.iloc[:5].mean(), 0., places=5)
        self.assertAlmostEqual((scores.obs * risk['size']).sum(), 0., places=5)

    def test_revision_available_later(self):
        # The 1 April report is physically unavailable until 5 April.
        reports = pd.DataFrame({'secid': [1]*3, 'org_name': ['a']*3, 'quarter': ['2024Q4']*3,
                                'report_date': [20231201,20240301,20240401],
                                'asof': [20231201,20240301,20240405]})
        for key in ['eps', 'roe', 'np']:
            reports[key] = [1., 2., 4.]
        with patch.object(DB, 'loads', return_value=reports):
            result = revisions([20240402,20240408])
        self.assertEqual(result[20240402].loc[1,'CONEPS'], 1.)
        self.assertEqual(result[20240408].loc[1,'CONEPS'], 3.)

    def test_market_exact_and_sparse(self):
        dates = CALENDAR.range(20230103, 20230831)
        frame = pd.DataFrame({'date': dates, 'pct_chg': np.arange(len(dates)), 'amount': 100.})
        with patch.object(DB, 'load', return_value=frame):
            market = SpecialDataSet.load('market84', dates=dates)
            sparse = SpecialDataSet.load('market84', dates=dates[70:72])
            self.assertEqual(market.shape, (1,len(dates),1,84))
            self.assertEqual(float(sparse.values[0,0,0,-2]), 1.)
            torch.testing.assert_close(market.values[:,70:72], sparse.values)
