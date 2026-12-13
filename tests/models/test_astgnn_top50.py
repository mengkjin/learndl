"""Daily ASTGNN candidate configurations and their head-focused training losses."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from src.res.algo import AlgoModule
from src.res.algo.nn.loss.loss import Loss
from src.res.algo.nn.model.gnn import Astgnn
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.runtime.data.operations import DataOperator
from src.res.model.runtime.metric.functions import LossFunction


class AstgnnTop50Test(unittest.TestCase):
    def test_candidate_training_paths(self):
        torch.manual_seed(42)
        stocks = 96
        inputs = [torch.randn(stocks, 30, dim) for dim in (6, 10)]
        returns = torch.randn(stocks, 1, 2)
        candidates = [
            ('neu10_polar', 'ccc', False, False, False),
            ('neu10_polar_mlp', 'ccc', True, False, False),
            ('neu10_polar_mlp_top', 'ccc', True, True, False),
            ('neu10_polar_mlp_top_graph', 'ccc', True, True, True),
            ('z5_polar', 'mse', False, False, False),
        ]
        for name, fit, mlp, top, graph in candidates:
            with self.subTest(name=name):
                cfg = ModelConfig(schedule_name=f'astgnn/astgnn_day_{name}', stage=0, resume=0,
                                  selection=0, short_test=False, vb_level='never',
                                  lifecycle_options={'mode': 'sparse', 'step': 2})
                self.assertEqual(cfg.labels, ['std_lag1_10' if fit == 'ccc' else 'y_raw5@rtn_lag1_5', 'rtn_lag1_20'])
                self.assertEqual((cfg.random_seed, cfg.window, cfg.max_epoch), (42, 2400, 200))
                self.assertEqual((cfg.weight_scheme('fit'), cfg.weight_scheme('test')), ('polar', 'equal'))
                labels, weights = DataOperator(cfg).standardize_y(returns)
                assert weights is not None
                labels, weights = labels[:, 0], weights[:, 0]
                self.assertLess(weights.min().item(), weights.max().item())
                params = dict(cfg.algo_config.params[0], input_dim=[6, 10])
                net = AlgoModule.get_nn('astgnn', params)
                assert isinstance(net, Astgnn)
                net.train()
                self.assertEqual(isinstance(net.alpha_net[0], nn.Sequential), mlp)
                self.assertEqual(net.variant, 'full' if graph else 'no_graph')

                batch = BatchInput(inputs, labels, weights, torch.zeros(stocks, 2, dtype=torch.long),
                                   torch.ones(stocks, dtype=torch.bool), np.array([20240102]), np.arange(stocks))
                pred, factors = net(inputs)
                torch.testing.assert_close(pred, factors['pred_alpha'])
                data = BatchData(batch, BatchOutput((pred, factors)))
                losses = LossFunction({}, net).losses(data, dataset='train')
                expected = {fit, 'rsquare', 'corr', 'turnover'}
                if top:
                    expected.add('soft_topk')
                    allocation = torch.softmax(pred / ((pred.std() + 1e-8) * .5), dim=0)
                    torch.testing.assert_close(losses['soft_topk'], -.1 * (allocation * labels[:, :1]).sum())
                self.assertEqual(set(losses), expected)
                weighted_fit = Loss.get(fit)(pred, labels[:, :1], weight=weights[:, :1])
                assert isinstance(weighted_fit, torch.Tensor)
                torch.testing.assert_close(losses[fit], weighted_fit)
                torch.stack(list(losses.values())).sum().backward()
                for param in net.parameters():
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all().item())
                readout = net.get_parameter('alpha_map_out.weight')
                before = readout.detach().clone()
                torch.optim.Adam(net.parameters()).step()
                self.assertFalse(torch.equal(readout, before))

    def test_soft_top_single_stock(self):
        pred = torch.tensor([[1.]], requires_grad=True)
        loss = Loss.get('soft_topk')(pred, torch.tensor([[2.]]))
        assert isinstance(loss, torch.Tensor)
        self.assertEqual(loss.item(), -2.)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred))
