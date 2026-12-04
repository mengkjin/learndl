"""Check that FF3's batched portfolio reductions preserve the regression inputs."""
from __future__ import annotations

from unittest import TestCase

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from src.res.factor.defs.stock.level0.behavior.behavior_ff3 import _portfolio_returns


def _portfolio_reference(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    def weighted_mean(rows: pd.DataFrame) -> pd.Series:
        totals = rows.groupby('date')[['mv_add', 'mv']].sum()
        return totals['mv_add'] / totals['mv']

    size = panel['mv'].groupby('date').rank(pct=True)
    value = panel['bp'].groupby('date').rank(pct=True)
    mkt = weighted_mean(panel).to_frame('mkt')
    hml = (weighted_mean(panel.loc[value >= 2 / 3]) - weighted_mean(panel.loc[value < 1 / 3])).rename('hml')
    smb = (weighted_mean(panel.loc[size < 0.5]) - weighted_mean(panel.loc[size >= 0.9])).rename('smb')
    return mkt, hml, smb


class FF3PortfolioReturnsTest(TestCase):
    def assert_portfolio_returns_match(self, panel: pd.DataFrame) -> None:
        ref_mkt, ref_hml, ref_smb = _portfolio_reference(panel)
        mkt, hml, smb = _portfolio_returns(panel)
        assert_frame_equal(mkt, ref_mkt, check_exact=True)
        assert_series_equal(hml, ref_hml, check_exact=True)
        assert_series_equal(smb, ref_smb, check_exact=True)

    def test_spread_dates_distinguish_missing_groups_from_missing_returns(self):
        index = pd.MultiIndex.from_product([[1, 2, 3, 4], range(6)], names=['date', 'secid'])
        panel = pd.DataFrame({
            'mv': [1.] * 6 + [1., 2., 3., np.nan, np.nan, np.nan] + [0., 0., 0., 3., 4., 5.] + [np.nan] * 6,
            'bp': [1.] * 6 + [1., 2., 3., np.nan, np.nan, np.nan] + [0., 0., 0., 3., 4., np.inf] + [np.nan] * 6,
            'mv_add': np.arange(24, dtype=float),
        }, index=index)
        panel.loc[3, 'mv_add'] = np.nan
        self.assert_portfolio_returns_match(panel)
        self.assert_portfolio_returns_match(panel.iloc[:0])
        self.assert_portfolio_returns_match(panel.loc[[1]])

    def test_float_precision_and_sum_order(self):
        rng = np.random.default_rng(31)
        index = pd.MultiIndex.from_product([[2, 1], range(257)], names=['date', 'secid'])
        panel = pd.DataFrame({
            'mv': rng.uniform(1, 1e4, len(index)),
            'bp': rng.uniform(0, 20, len(index)),
            'mv_add': rng.normal(size=len(index)) * 1e12,
        }, index=index)
        panel.iloc[0:6, 2] = [1e16, 1., -1e16, np.inf, -np.inf, np.nan]
        for dtype in ('float32', 'float64'):
            with self.subTest(dtype=dtype):
                self.assert_portfolio_returns_match(panel.astype(dtype))
