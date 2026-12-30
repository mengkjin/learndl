"""Check MASTER daily feature timing, units and missing-bar behavior."""
from __future__ import annotations

import math
import unittest

import torch

from src.res.algo.nn.model.master_features import DAILY_FEATURES, daily_features
from src.res.algo.nn.master_input import WARMUP

__all__ = []


def _bars(days: int) -> torch.Tensor:
    time = torch.arange(days, dtype=torch.float64)
    close = (time * 0.01).exp()
    turnover = torch.expm1(time * 0.05)
    return torch.stack((close, close, close * 1.03, close * 0.99, close * 0.995, turnover), -1)[None]


class MasterFeaturesTest(unittest.TestCase):
    def test_windows_end_at_each_signal_and_use_all_twenty_returns(self):
        self.assertEqual((WARMUP, len(set(DAILY_FEATURES))), (20, 24))
        features = daily_features(_bars(24))
        self.assertEqual(features.shape, (1, 4, 24))
        row = dict(zip(DAILY_FEATURES, features[0, 0].tolist(), strict=True))
        self.assertAlmostEqual(row['return'], 0.5)
        self.assertAlmostEqual(row['gap'], 0.5)
        self.assertAlmostEqual(row['range'], math.log(1.03 / 0.99) / 0.03)
        self.assertAlmostEqual(row['close_position'], -0.5)
        self.assertAlmostEqual(row['close_vs_vwap'], -math.log(0.995) / 0.01)
        self.assertAlmostEqual(row['log_turnover'], 1.)
        self.assertAlmostEqual(row['turnover_change'], 0.05)
        for days in (5, 20):
            self.assertAlmostEqual(row[f'momentum_{days}'], 0.5 * math.sqrt(days))
            self.assertAlmostEqual(row[f'volatility_{days}'], 0.)
            self.assertAlmostEqual(row[f'efficiency_{days}'], 1.)
            self.assertAlmostEqual(row[f'direction_balance_{days}'], 1.)
            self.assertAlmostEqual(row[f'turnover_shock_{days}'], 0.05 * (days - 1) / 2)
            self.assertAlmostEqual(row[f'return_turnover_corr_{days}'], 0.)

    def test_point_in_time_single_window_matches_sequence_and_price_scale_cancels(self):
        bars = _bars(27)
        bars[:, 14, :5] *= 0.98
        scaled = bars.clone()
        scaled[..., :5] *= 270
        expected = daily_features(bars)
        together = daily_features(torch.cat((bars, scaled), 0))
        torch.testing.assert_close(together, expected.expand_as(together))
        for i in range(expected.size(1)):
            one = daily_features(bars[:, i:i + WARMUP + 1])
            torch.testing.assert_close(one, expected[:, i:i + 1])
        changed = bars.clone()
        changed[:, 25:] *= 7
        torch.testing.assert_close(daily_features(changed)[:, :5], expected[:, :5])
        corr = torch.corrcoef(torch.stack((bars[0, :, 1].log().diff()[:20], bars[0, 1:21, 5].log1p())))
        torch.testing.assert_close(expected[0, 0, DAILY_FEATURES.index('return_turnover_corr_20')], corr[0, 1])

    def test_halts_flat_and_invalid_quotes_are_finite(self):
        bars = _bars(22).repeat(4, 1, 1)
        bars[0] = 0
        bars[1] = 1
        bars[2, 20, 5] = 0
        bars[3, 20, :5] = torch.tensor([torch.nan, -1, torch.inf, 0, -torch.inf])
        for dtype in (torch.float32, torch.bfloat16):
            features = daily_features(bars.to(dtype))
            self.assertEqual(features.dtype, dtype)
            self.assertTrue(torch.isfinite(features).all())
            self.assertLessEqual(features.abs().max().item(), 6)
            for name in ('return', 'range', 'close_position', 'close_vs_vwap', 'gap'):
                self.assertFalse(features[:, 0, DAILY_FEATURES.index(name)].any())
            self.assertEqual(features[:, 0, DAILY_FEATURES.index('inactive')].tolist(), [1., 0., 1., 1.])
            self.assertEqual(features[3, 1, DAILY_FEATURES.index('return')], 0.)
            self.assertAlmostEqual(features[2, 1, DAILY_FEATURES.index('inactive_fraction_5')].item(), 0.2, places=3)

    def test_rejects_wrong_input(self):
        for bars in (_bars(20), _bars(21)[0], _bars(21)[..., :5], _bars(21).long()):
            with self.assertRaisesRegex(ValueError, 'day bars'):
                daily_features(bars)
