"""Validate the causal timing, economic definitions and missingness of full JEPA features."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data.preprocess.jepa_full import (
    CONTEXT_DAYS, FEATURE_NAMES, GROUP_SIZES, HISTORY_DAYS, build_features, load_benchmark,
)
from src.proj import DB

__all__ = []


def _bars(n: int, t: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(121)
    close = np.exp(rng.normal(0, 0.02, (n, t)).cumsum(1))
    op = close * np.exp(rng.normal(0, 0.01, (n, t)))
    values = np.stack((op, close, 1.01 * np.maximum(op, close), 0.99 * np.minimum(op, close),
                       (op + close) / 2, rng.uniform(0.1, 2., (n, t))), axis=-1)
    index = np.exp(rng.normal(0, 0.01, t).cumsum())
    return torch.from_numpy(values), torch.from_numpy(index)


class FullFeaturesTest(TestCase):
    def test_formulas_and_alignment(self):
        day, index = _bars(6, HISTORY_DAYS)
        asset, market, ew = build_features(day, index)
        self.assertEqual(GROUP_SIZES, (6, 5, 5, 6, 6, 12))
        self.assertEqual(len(set(FEATURE_NAMES)), 40)
        self.assertEqual(asset.shape, (6, 189, 28))
        self.assertEqual(market.shape, (189, 12))
        torch.testing.assert_close(ew, market[:, 0], equal_nan=True)
        for tensor in (asset, market, ew):
            self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(int(asset.isfinite().all((0, 2)).sum()), CONTEXT_DAYS)
        self.assertEqual(int(market.isfinite().all(1).sum()), CONTEXT_DAYS)
        panel = day.numpy()
        op, close, high, low, vwap, turn = panel[0].T
        r = np.diff(np.log(close))
        m = np.log((panel[:, 1:, 1] / panel[:, :-1, 1]).mean(0))
        b = np.diff(np.log(index.numpy()))
        h = np.log(high / low)
        beta, offset = np.polyfit(m[-63:], r[-63:], 1)
        residuals = r[-63:] - offset - beta * m[-63:]
        expected = [
            r[-1], r[-5:].sum(), r[-21:].sum(), r[-63:].sum(),
            np.log(op[-1] / close[-2]), np.log(close[-1] / op[-1]),
            r[-5:].std(), r[-21:].std(), r[-63:].std(), np.sqrt((np.minimum(r[-21:], 0.) ** 2).mean()),
            np.sqrt((h[-21:] ** 2).mean() / (4 * np.log(2))),
            h[-1], 2 * np.log(close[-1] / low[-1]) / h[-1] - 1, np.log(close[-1] / vwap[-1]),
            np.log(close[-21:].max() / close[-1]),
            2 * np.log(close[-1] / low[-63:].min()) / np.log(high[-63:].max() / low[-63:].min()) - 1,
            np.log1p(turn[-1]), turn[-5:].mean(), turn[-21:].mean(), turn[-21:].std() / turn[-21:].mean(),
            abs(r[-21:]).sum() / turn[-21:].sum(), np.corrcoef(r[-21:], turn[-21:])[0, 1],
            r[-1] - m[-1], (r - m)[-5:].sum(), (r - m)[-21:].sum(), beta, residuals.std(),
            np.corrcoef(r[-21:], m[-21:])[0, 1],
            m[-1], m[-5:].sum(), m[-21:].sum(), m[-21:].std(),
            np.log(panel[:, -1, 1] / panel[:, -2, 1]).std(),
            np.sign(panel[:, -1, 1] - panel[:, -2, 1]).mean(), 1.,
            b[-1], b[-5:].sum(), b[-21:].sum(), b[-63:].sum(), b[-21:].std(),
        ]
        np.testing.assert_allclose(torch.cat((asset[0, -1], market[-1])).numpy(), expected, atol=1e-7)

    def test_prefix_slice_and_scale_across_chunk_boundaries(self):
        day, index = _bars(515, 261)
        baseline = build_features(day, index)
        prefix = build_features(day[:, :220], index[:220])
        window = build_features(day[:, -64:], index[-64:])
        altered = day.flip(0)
        altered[:, :, :5] *= torch.arange(1, 516)[:, None, None]
        modified = build_features(altered, 4 * index)
        for original, early, recent, scaled in zip(baseline, prefix, window, modified, strict=True):
            time = int(original.ndim == 3)
            torch.testing.assert_close(original.narrow(time, 0, 220), early, equal_nan=True)
            torch.testing.assert_close(original.select(time, -1), recent.select(time, -1), equal_nan=True)
            torch.testing.assert_close(original, scaled.flip(0) if time else scaled, equal_nan=True)

    def test_pairwise_observation_and_previous_universe(self):
        day = torch.ones(5, 2, 6)
        day[0, 1, :5] = 2.
        day[1, 1, :5] = 0.5
        day[2, 1, 5] = 0.
        day[3, 1] = torch.nan
        day[4, 0] = torch.nan
        asset, market, ew = build_features(day, torch.ones(2))
        self.assertAlmostEqual(float(ew[1]), np.log(3.5 / 3))
        self.assertEqual(float(market[1, 5]), 0.)
        self.assertEqual(float(market[1, 6]), 2 / 4)
        self.assertEqual(float(asset[2, 1, 12]), 0.)
        self.assertTrue(asset[3:, 1, 0].isnan().all())
        self.assertTrue(ew[0].isnan())

    def test_constant_windows_have_no_beta_or_correlation(self):
        day = torch.full((5, 400, 6), 0.1, dtype=torch.float64)
        day[:, :, :5] = torch.exp(torch.arange(400, dtype=torch.float64) * 0.01)[None, :, None]
        asset, _, _ = build_features(day, day[0, :, 1])
        for name in ('return_turn_corr_21', 'beta_63', 'market_corr_21'):
            self.assertTrue(asset[:, 63:, FEATURE_NAMES.index(name)].isnan().all())

    def test_missing_windows_recover_independently(self):
        day, index = _bars(3, 200)
        day[0, 71, 1] = 0.
        day[1, 71, 5] = torch.inf
        index[71] = torch.nan
        assets, market, _ = build_features(day, index)
        self.assertTrue(assets[0, 71:77, 1].isnan().all())
        self.assertTrue(assets[0, 77, 1].isfinite())
        self.assertTrue(assets[1, 71, 0].isfinite())
        self.assertTrue(assets[1, 71:76, 17].isnan().all())
        self.assertTrue(assets[1, 76, 17].isfinite())
        self.assertTrue(market[71:135, 10].isnan().all())
        self.assertTrue(market[135, 10].isfinite())
        self.assertFalse(assets.isinf().any() or market.isinf().any())
        with self.assertRaises(ValueError):
            build_features(day, index[:-1])

    def test_local_index_date_alignment_and_gaps(self):
        dates = np.arange(20240102, 20240106)
        frame = pd.DataFrame({'trade_date': dates[[3, 2, 0]].astype(str), 'close': [4., 0., 1.]})
        with patch.object(DB, 'load', return_value=frame) as load:
            aligned = load_benchmark(dates)
            load.assert_called_once_with('index_daily', '000300.SH')
            torch.testing.assert_close(aligned, torch.tensor([1., torch.nan, torch.nan, 4.]), equal_nan=True)
        with patch.object(DB, 'load', return_value=pd.concat([frame, frame])):
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_benchmark(dates)
        with self.assertRaisesRegex(ValueError, 'increasing'):
            load_benchmark(dates[::-1])
