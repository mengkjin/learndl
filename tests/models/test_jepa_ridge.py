"""Test the expanding Stock JEPA prior against a direct materialized history fit."""
from __future__ import annotations

import unittest

import torch
from torch import Tensor

from src.data.preprocess.jepa_ridge import ExpandingRidge, RidgeSnapshot, SNAPSHOT_SIZE, _targets

__all__ = []


def _panel() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    rng = torch.Generator().manual_seed(136)
    n, t = 7, 64
    asset = torch.randn(n, t, 28, dtype=torch.float64, generator=rng)
    market = torch.randn(t, 12, dtype=torch.float64, generator=rng)
    close = (0.02 * asset[:, :, 0].cumsum(dim=1)).exp()
    ew_log = 0.01 * market[:, 0]
    eligible = torch.rand(n, t, generator=rng) > 0.1
    return asset, market, close, ew_log, eligible


def _reference(panel: tuple[Tensor, Tensor, Tensor, Tensor, Tensor], query: Tensor) -> tuple[int, Tensor, Tensor]:
    """Build training rows one at a time and fit an explicit unpenalized intercept."""
    asset, market, close, ew_log, eligible = panel
    inputs, outcomes = [], []
    for row, t in eligible[:, :-21].nonzero().tolist():
        path = close[row, t:t + 22].log()
        ew = ew_log[t + 1:t + 22]
        if not (path.isfinite().all() and ew.isfinite().all()):
            continue
        inputs.append(torch.cat((asset[row, t], market[t])))
        targets = []
        for h in (5, 21):
            history = path[:h + 1]
            returns = history.diff()
            drawdown = min(history[j] - history[:j + 1].max() for j in range(h + 1))
            targets.extend((returns.sum(), returns.std(), drawdown, returns.sum() - ew[:h].sum()))
        outcomes.append(torch.stack(targets))
    x, y = torch.stack(inputs), torch.stack(outcomes)
    x[~x.isfinite()] = torch.nan
    mean = x.nanmean(dim=0)
    scale = (x - mean).square().nanmean(dim=0).sqrt().clamp_min(1e-6)
    z = ((x - mean) / scale).nan_to_num()
    design = torch.cat((torch.ones(len(x), 1, dtype=x.dtype), z), dim=1)
    penalty = 20 * torch.eye(41, dtype=x.dtype)
    penalty[0, 0] = 0
    beta = torch.linalg.solve(design.T @ design + penalty, design.T @ y)
    sy = y.std(dim=0, correction=0).clamp_min(1e-6)
    residual = (y - design @ beta).std(dim=0, correction=0).clamp_min(1e-4)
    log_scale = (residual / sy).clamp_min(1e-4).log()
    test = (query - mean) / scale
    test = test.masked_fill(~test.isfinite(), 0.).clamp(-8., 8.)
    pred = ((test @ beta[1:] + beta[0] - y.mean(dim=0)) / sy).clamp(-8., 8.)
    return len(y), test, torch.cat((pred, log_scale.expand_as(pred)), dim=1)


class JepaRidgeTest(unittest.TestCase):
    def test_expanding_snapshots_match_direct_fit_and_keep_their_history(self):
        panel = _panel()
        asset, market, close, ew, eligible = panel
        asset[0, 5, 1] = torch.inf
        asset[:, :17, 2] = torch.nan
        asset[..., 3] = 0.025
        market[8, 0] = -torch.inf
        market[:, -1] = torch.nan
        close[3, 26] = 0.
        ew[33] = torch.nan
        query = torch.cat((asset[:, -1], market[-1].expand(len(asset), -1)), dim=1)
        query[0, :3] = torch.tensor([torch.nan, torch.inf, -torch.inf])
        query[1, 7] = 50.
        query[:, -1] = 2.
        n, std, pred = _reference(panel, query)
        ridge = ExpandingRidge()
        ridge.update(asset[:, :38], market[:38], close[:, :38], ew[:38], eligible[:, :38])
        old = ridge.snapshot()
        frozen = old.pack()
        ridge.update(asset[:, 17:], market[17:], close[:, 17:], ew[17:], eligible[:, 17:])
        recent = ridge.snapshot()
        self.assertEqual(recent.count, n)
        self.assertGreater(n, old.count)
        torch.testing.assert_close(old.pack(), frozen, rtol=0., atol=0.)
        torch.testing.assert_close(recent.standardize(query[None]), std[None], rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(recent.prior(query), pred, rtol=1e-9, atol=1e-9)
        self.assertEqual(recent.pack().shape, (SNAPSHOT_SIZE,))
        self.assertTrue(recent.pack().isfinite().all())
        restored = RidgeSnapshot.unpack(recent.pack().float())
        self.assertEqual(restored.count, 0)
        torch.testing.assert_close(restored.prior(query.float()), pred.float())

    def test_targets_use_signal_close_and_daily_equal_weight_returns(self):
        log_close = torch.zeros(1, 22, dtype=torch.float64)
        log_close[0, 1:] = -0.15
        log_close[0, 5:] = 0.1
        log_close[0, 21] = -0.2
        ew = torch.arange(1, 22, dtype=torch.float64)[None] / 1000
        targets = _targets(log_close, ew)
        vol5 = ((0.15**2 + 0.25**2 - 0.1**2 / 5) / 4)**0.5
        vol21 = ((0.15**2 + 0.25**2 + 0.30**2 - 0.2**2 / 21) / 20)**0.5
        expected = torch.tensor([[0.1, vol5, -0.15, 0.085, -0.2, vol21, -0.3, -0.431]], dtype=torch.float64)
        torch.testing.assert_close(targets, expected)

    def test_only_complete_outcomes_count_and_origin_eligibility_is_local(self):
        asset, market, close, ew, eligible = _panel()
        eligible.zero_()
        eligible[:4, 0] = True
        eligible[4:, -21:] = True
        ew[0] = torch.nan
        close[0, 0] = torch.nan
        close[1, 21] = torch.nan
        close[2, 7] = -1.
        ridge = ExpandingRidge()
        ridge.update(asset[:, :21], market[:21], close[:, :21], ew[:21], eligible[:, :21])
        with self.assertRaisesRegex(ValueError, 'historical'):
            ridge.snapshot()
        ridge.update(asset, market, close, ew, eligible)
        self.assertEqual(ridge.count, 1)
        self.assertTrue(ridge.snapshot().prior(torch.zeros(3, 40)).isfinite().all())
        with self.assertRaisesRegex(ValueError, 'aligned'):
            ridge.update(asset, market[1:], close, ew, eligible)
        with self.assertRaisesRegex(ValueError, 'length'):
            RidgeSnapshot.unpack(torch.zeros(SNAPSHOT_SIZE + 1))
