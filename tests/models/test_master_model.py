"""Numerical and information-set checks for the family of daily MASTER networks."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.res.algo import AlgoModule
from src.res.algo.nn.model.master import MASTER
from src.res.model.runtime.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.runtime.metric.functions import LossFunction

__all__ = []


def _network(**kwargs) -> MASTER:
    params = dict(input_dim=[6, 63], hidden_dim=16, tokens=4, slots=3, query_chunk=5)
    net = AlgoModule.get_nn('master', params | kwargs)
    assert isinstance(net, MASTER)
    return net


class MasterModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        n = 13
        close = torch.randn(n, 24).mul(0.02).cumsum(1).exp()
        self.day = torch.stack((close * 0.99, close, close * 1.02, close * 0.98,
                                close * 1.01, torch.rand_like(close) * 5), dim=-1)
        self.market = torch.randn(1, 1, 63)
        self.batch = BatchInput([self.day, self.market], torch.randn(n, 1), None,
                                torch.zeros(n, 2, dtype=torch.long), torch.ones(n, dtype=torch.bool),
                                np.array([20240102]), np.arange(n))

    def test_signal_date_gate_and_matched_ungated_control(self):
        torch.manual_seed(42)
        model = _network()
        torch.manual_seed(42)
        control = _network(market_gate=False)
        for name, value in control.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name])
        weights = model.feature_weights(self.market)
        torch.testing.assert_close(weights.mean(), torch.tensor(1.))
        self.assertTrue((weights > 0).all())
        other = [self.day, -self.market]
        self.assertFalse(torch.allclose(model(self.batch)[0], model(other)[0]))
        torch.testing.assert_close(control(self.batch)[0], control(other)[0])
        with self.assertRaisesRegex(ValueError, 'shared'):
            model([self.day, self.market.expand(len(self.day), -1, -1)])
        self.batch.i[0, 1] = 1
        with self.assertRaisesRegex(ValueError, 'single-date'):
            model(self.batch)

    def test_peers_permutation_singleton_and_no_supervision_in_forward(self):
        order = torch.randperm(len(self.day))
        changed = self.day.clone()
        changed[1:, :, 5] += 10.
        for mode in ('local', 'latent', 'dense'):
            with self.subTest(mode=mode):
                model = _network(peer_mode=mode)
                pred, other = model(self.batch.x)
                self.assertEqual(pred.shape, (13, 1))
                self.assertEqual(other['hidden'].shape, (13, 16))
                self.batch.y.uniform_()
                torch.testing.assert_close(pred, model(self.batch)[0])
                torch.testing.assert_close(pred[order], model([self.day[order], self.market])[0])
                self.assertEqual(model([self.day[:1], self.market])[0].shape, (1, 1))
                updated = model([changed, self.market])[0]
                self.assertEqual(torch.allclose(updated[0], pred[0]), mode == 'local')

    def test_dense_query_chunk_matches_full_universe_softmax(self):
        model = _network(peer_mode='dense')
        x = torch.randn(13, 4, 16, requires_grad=True)
        actual = model.peer_message(x)
        # Independent reference for two heads and four dates.
        q, k, v = model.qkv(x).view(13, 4, 3, 2, 8).unbind(2)
        logits = torch.einsum('ithd,jthd->thij', q, k) / 8**0.5
        y = torch.einsum('thij,jthd->ithd', logits.softmax(-1), v)
        expected = model.mix(y.flatten(2))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x, retain_graph=True)[0],
                                   torch.autograd.grad(expected.sum(), x)[0])

    def test_latent_has_no_stock_square_attention(self):
        shapes = []
        sdpa = F.scaled_dot_product_attention

        def observe(q, k, v, *args, **kwargs):
            shapes.append((q.size(-2), k.size(-2)))
            return sdpa(q, k, v, *args, **kwargs)

        model = _network()
        with patch.object(F, 'scaled_dot_product_attention', side_effect=observe):
            model(self.batch)
        self.assertIn((3, 13), shapes)
        self.assertIn((13, 3), shapes)
        self.assertNotIn((13, 13), shapes)

    def test_multiscale_compresses_only_older_sessions(self):
        model = _network(weekly_tokens=2)
        with self.assertRaisesRegex(ValueError, '32 unnormalized'):
            model(self.batch)
        day = torch.cat((self.day[:, :8], self.day), 1)
        with patch.object(model.embed, 'forward', wraps=model.embed.forward) as embed:
            model([day, self.market])
        inputs = embed.call_args.args[0]
        self.assertEqual(inputs.shape, (13, 4, 24))
        from src.res.algo.nn.model.master_features import daily_features
        raw = daily_features(day) * model.feature_weights(self.market)
        torch.testing.assert_close(inputs[:, 0], raw[:, :5].mean(1))
        torch.testing.assert_close(inputs[:, 1], raw[:, 5:10].mean(1))
        torch.testing.assert_close(inputs[:, 2:], raw[:, -2:])

    def test_masked_loss_checkpoint_gradients_and_strict_reload(self):
        self.batch.y[0] = torch.nan
        for mode in ('latent', 'dense', 'local'):
            with self.subTest(mode=mode):
                plain, checked = _network(peer_mode=mode), _network(peer_mode=mode)
                checked.load_state_dict(plain.state_dict(), strict=True)
                checked.set_activation_checkpointing(True)
                predictions = []
                for model in (plain, checked):
                    torch.manual_seed(37)
                    data = BatchData(self.batch, BatchOutput(model.train()(self.batch)))
                    predictions.append(data.output.pred)
                    losses = LossFunction({'mse': {}}, model).losses(data)
                    loss, = losses.values()
                    torch.testing.assert_close(loss, F.mse_loss(data.output.pred[1:], self.batch.y[1:]))
                    loss.backward()
                torch.testing.assert_close(*predictions)
                for (key, p), cp in zip(plain.named_parameters(), checked.parameters(), strict=True):
                    assert p.grad is not None and cp.grad is not None, key
                    self.assertTrue(torch.isfinite(p.grad).all(), key)
                    torch.testing.assert_close(p.grad, cp.grad)
                for a, b in zip(plain.buffers(), checked.buffers(), strict=True):
                    torch.testing.assert_close(a, b)
                with patch('src.res.algo.nn.layer.checkpoint.checkpoint', side_effect=AssertionError):
                    checked.eval()(self.batch)
                    with torch.no_grad():
                        checked.train()(self.batch)
