"""Analytic forecasts, point-in-time membership and missingness for the daily JEPA prior."""
from __future__ import annotations

import math
import unittest

import torch

from src.data.preprocess.jepa import rolling_prior

__all__ = []


class JepaPriorTest(unittest.TestCase):
    @staticmethod
    def one_origin() -> torch.Tensor:
        # Only T-21 (index 99) has enough past data. Both stocks jump at entry,
        # then move in opposite directions on the fifth holding day.
        panel = torch.ones(2, 121, 6, dtype=torch.float64)
        panel[:, :79] = torch.nan
        panel[:, 100:, :5] = 2.
        sign = torch.tensor([1., -1.], dtype=torch.float64)
        panel[:, 105:, :5] *= torch.exp(0.1 * sign)[:, None, None]
        # Only the log(close/VWAP) feature varies at the fit origin.
        panel[:, [99, 120], 4] *= torch.exp(-0.01 * sign)[:, None]
        return panel

    def test_analytic_single_slope_entry_and_targets(self):
        panel = self.one_origin().requires_grad_()
        prior = rolling_prior(panel)
        self.assertFalse(prior.requires_grad)
        self.assertEqual(prior.dtype, torch.float32)
        self.assertEqual(prior.shape, (2, 16))
        # Ridge shrinkage on a standardized +/-1 regressor.
        expected = torch.tensor([10., -10.]) / 1.1
        market = 100 * math.log(math.cosh(0.1))
        for i, h in ((0, 5), (4, 20)):
            torch.testing.assert_close(prior[:, i], expected)
            torch.testing.assert_close(prior[:, i + 1], torch.full((2,), 10 * math.sqrt(h - 1) / h))
            torch.testing.assert_close(prior[:, i + 2], 5 - expected / 2)
            torch.testing.assert_close(prior[:, i + 3], expected - market)
            torch.testing.assert_close(prior[:, i + 8], torch.full((2,), 10 / 11))

    def test_short_outcome_survives_later_disappearance(self):
        panel = self.one_origin()
        before = rolling_prior(panel)
        panel[1, 106:] = torch.nan
        after = rolling_prior(panel)
        torch.testing.assert_close(before[0, :4], after[0, :4])
        torch.testing.assert_close(before[:, 8:12], after[:, 8:12])
        self.assertAlmostEqual(float(after[1, 0]), 0., places=5)  # mean fallback
        self.assertAlmostEqual(float(after[0, 4]), 10., places=5)  # one complete long path

    def test_empty_fit_and_bad_prices(self):
        panel = torch.full((4, 121, 6), torch.nan)
        panel[1] = 0.
        panel[2] = torch.inf
        panel[3] = -1.
        torch.testing.assert_close(rolling_prior(panel), torch.zeros(4, 16))
        for wrong in (panel[:, 1:], panel[:, :, :5], panel[:, :, None]):
            with self.assertRaisesRegex(ValueError, 'CPU day panel'):
                rolling_prior(wrong)

    def test_scale_and_permutation_invariance(self):
        rng = torch.Generator().manual_seed(13)
        panel = (0.02 * torch.randn(40, 121, 6, generator=rng)).exp()
        reference = rolling_prior(panel)
        panel[:, :, :5] *= torch.arange(1, 41)[:, None, None]
        torch.testing.assert_close(rolling_prior(panel.flip(0)).flip(0), reference, atol=2e-5, rtol=2e-5)
