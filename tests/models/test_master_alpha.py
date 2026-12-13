"""Check Qlib column semantics separately from MASTER batch scaling and market gating."""
from __future__ import annotations

import unittest

import torch

from src.res.algo import AlgoModule
from src.res.algo.nn.model.master import MASTER
from src.res.algo.nn.model.master_alpha import ALPHA158, ALPHA360, alpha158, alpha360, scale_alpha

__all__ = []

# Raw final row for _sample(), evaluated by pyqlib 0.9.7 Alpha158DL through
# LocalExpressionProvider. Keep the named oracle independent of the torch implementation.
_EXPECTED: dict[str, float | list[float]] = {
    'KMID': 0,
    'KLEN': 0.0630630627,
    'KMID2': 0,
    'KUP': 0.0360360369,
    'KUP2': 0.571428597,
    'KLOW': 0.0270270277,
    'KLOW2': 0.428571433,
    'KSFT': -0.00900900923,
    'KSFT2': -0.142857149,
    'OPEN0': 1,
    'HIGH0': 1.03603601,
    'LOW0': 0.972972989,
    'VWAP0': 1.00450456,
    'ROC': [1, 0.990990996, 0.945945919, 1.01801801, 1.01801801],
    'MA': [0.963963985, 0.962162137, 0.96486485, 0.965765774, 0.962762773],
    'STD': [0.0220674761, 0.0381747708, 0.03730575, 0.0369865336, 0.037877325],
    'BETA': [0.00900900923, 0.0010920011, 0.0003115898, -0.000200422888, 0.000173721928],
    'RSQR': [0.416666657, 0.00750075001, 0.00244164746, 0.00227566902, 0.006415796],
    'RESI': [0.0180180185, 0.0329238325, 0.0321750306, 0.0371403657, 0.032112442],
    'MAX': [1.03603601, 1.06306303, 1.07207203, 1.07207203, 1.07207203],
    'MIN': [0.918918908, 0.873873889, 0.873873889, 0.873873889, 0.873873889],
    'QTLU': [0.9711712, 1, 1, 1, 1],
    'QTLD': [0.945945919, 0.938738763, 0.938738763, 0.938738763, 0.909909904],
    'RANK': [1, 0.850000024, 0.850000024, 0.850000024, 0.841666639],
    'RSV': [0.692307711, 0.666666687, 0.636363626, 0.636363626, 0.636363626],
    'IMAX': [1, 0.100000001, 0.349999994, 0.566666663, 0.283333331],
    'IMIN': [0.400000006, 0.400000006, 0.200000003, 0.233333334, 0.0500000007],
    'IMXD': [0.600000024, -0.300000012, 0.150000006, 0.333333343, 0.233333334],
    'CORR': [-0.438931167, -0.487285286, -0.361231476, -0.258381963, -0.0959497169],
    'CORD': [-0.581135094, -0.322374195, -0.174404845, -0.154318213, -0.0881602913],
    'CNTP': [0.400000006, 0.5, 0.5, 0.466666669, 0.466666669],
    'CNTN': [0.400000006, 0.400000006, 0.400000006, 0.466666669, 0.466666669],
    'CNTD': [0, 0.100000001, 0.100000001, 0, 0],
    'SUMP': [0.5, 0.509433985, 0.529411793, 0.493506491, 0.497041434],
    'SUMN': [0.5, 0.490566045, 0.470588237, 0.506493509, 0.502958596],
    'SUMD': [0, 0.0188679248, 0.0588235296, -0.012987013, -0.00591715984],
    'VMA': [1.15254235, 1.13474572, 1.1538136, 1.1474576, 1.14788139],
    'VSTD': [0.167681009, 0.209323749, 0.230881974, 0.220469326, 0.218326747],
    'WVMA': [0.733145714, 0.757471263, 0.800940216, 0.843191266, 0.753406048],
    'VSUMP': [0.555555582, 0.438095242, 0.514018714, 0.498338878, 0.496688753],
    'VSUMN': [0.444444448, 0.561904788, 0.485981315, 0.501661122, 0.503311276],
    'VSUMD': [0.111111112, -0.123809524, 0.0280373823, -0.00332225906, -0.00662251655],
}


def _sample() -> torch.Tensor:
    t = torch.arange(68)
    close = 100 + (7 * t + t.square()) % 17
    op = close + t % 3 - 1
    volume = 1000 + 30 * ((11 * t + t.square()) % 29)
    return torch.stack((op, close, close + 2 + t % 5, close - 3, close + 0.5, volume), -1)[None]


class MasterAlphaTest(unittest.TestCase):
    def test_alpha158_all_qlib_columns(self):
        expected = {}
        for name, value in _EXPECTED.items():
            if isinstance(value, list):
                for d, v in zip((5, 10, 20, 30, 60), value, strict=True):
                    expected[f'{name}{d}'] = v
            else:
                expected[name] = value
        self.assertEqual(len(expected), 158)
        self.assertEqual(tuple(expected), ALPHA158)
        actual = alpha158(_sample())
        self.assertEqual(actual.shape, (1, 8, 158))
        torch.testing.assert_close(actual[0, -1], torch.tensor(list(expected.values())), rtol=1e-5, atol=1e-6)

    def test_alpha360_fields_and_per_token_denominators(self):
        bars = _sample()[:, 1:]
        actual = alpha360(bars)
        self.assertEqual(actual.shape, (1, 8, 360))
        fields = {'CLOSE': 1, 'OPEN': 0, 'HIGH': 2, 'LOW': 3, 'VWAP': 4, 'VOLUME': 5}
        names = []
        for field, col in fields.items():
            for lag in range(59, -1, -1):
                den = bars[:, 59:, 5] + 1e-12 if col == 5 else bars[:, 59:, 1]
                torch.testing.assert_close(actual[..., len(names)], bars[:, 59 - lag:67 - lag, col] / den)
                names.append(f'{field}{lag}')
        self.assertEqual(tuple(names), ALPHA360)

    def test_rolling_boundaries_flat_bars_and_future_independence(self):
        bars = torch.cat((_sample(), torch.ones_like(_sample())))
        for fn, warmup in ((alpha158, 60), (alpha360, 59)):
            with self.assertRaises(ValueError):
                fn(bars[:, :warmup])
            raw = fn(bars)
            torch.testing.assert_close(fn(bars[:, -warmup - 1:]), raw[:, -1:], equal_nan=True)
            changed = bars.clone()
            changed[:, -1] *= 2
            torch.testing.assert_close(fn(changed)[:, :-1], raw[:, :-1], equal_nan=True)
            self.assertTrue(torch.isfinite(scale_alpha(raw)).all())
        flat = dict(zip(ALPHA158, alpha158(bars)[1, -1], strict=True))
        for col in ('RSQR5', 'CORR20', 'CORD60'):
            self.assertTrue(flat[col].isnan())
        for col in ('BETA5', 'RESI60', 'SUMN10', 'VSUMD30', 'WVMA20'):
            self.assertEqual(flat[col], 0)
        self.assertAlmostEqual(flat['RANK5'].item(), 0.6)
        self.assertAlmostEqual(flat['IMAX5'].item(), 0.2)
        self.assertAlmostEqual(flat['IMIN5'].item(), 0.2)

    def test_scaling_is_cross_sectional_and_ignores_undefined_correlations(self):
        raw = torch.tensor([[1., 1.], [2., 1.], [3., 1.], [4., 2.], [100., torch.nan]])[:, None]
        scaled = scale_alpha(raw)
        self.assertEqual(scaled[-1, 0].tolist(), [3., 0.])
        self.assertGreater(scaled[3, 0, 1].item(), 0.)
        self.assertAlmostEqual(scaled[3, 0, 0].item(), 1 / 1.4826)
        torch.testing.assert_close(scale_alpha(torch.cat((raw, raw * 100), 1))[:, :1], scaled)
        torch.testing.assert_close(scale_alpha(raw[:1]), torch.zeros_like(raw[:1]))

    def test_gate_width_and_stock_permutation(self):
        for name, columns in (('alpha158', ALPHA158), ('alpha360', ALPHA360)):
            params = dict(feature_set=name, input_dim=[6, 63], tokens=8, hidden_dim=16, dropout=0.)
            net = AlgoModule.get_nn('master', params).eval()
            assert isinstance(net, MASTER)
            self.assertEqual(net.feature_names, columns)
            market = torch.ones(1, 1, 63)
            weights = net.feature_weights(market)
            self.assertEqual(weights.shape, (1, 1, len(columns)))
            torch.testing.assert_close(weights.mean(), torch.tensor(1.))
            ungated = AlgoModule.get_nn('master', params | {'market_gate': False})
            assert isinstance(ungated, MASTER)
            torch.testing.assert_close(ungated.feature_weights(market), torch.ones_like(weights))
            day = _sample().roll(1, 1)
            bars = torch.cat([day.roll(i, 1) for i in range(7)])[:, -net.history:]
            with torch.no_grad():
                score, _ = net([bars, market])
                reverse, _ = net([bars.flip(0), market])
                torch.testing.assert_close(score.flip(0), reverse, rtol=1e-5, atol=1e-6)
