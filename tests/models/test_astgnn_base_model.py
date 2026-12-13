"""Numerical and training-interface checks for the daily five-day return controls."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from src.proj import Const
from src.res.algo import AlgoModule
from src.res.algo.nn.model.astgnn_base import _common_target
from src.res.model.runtime.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.runtime.metric.functions import LossFunction


class AstgnnBaseTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.n = 18
        self.industry = F.one_hot(torch.arange(self.n) % 4, 6).float()
        self.inputs = [
            torch.randn(self.n, 5, 6), self.industry[:, None],
            torch.randn(self.n, 5, len(Const.Factor.RISK.style)),
        ]
        self.label = torch.randn(self.n, 1)
        self.label = (self.label - self.label.mean()) / self.label.std()
        self.params = dict(input_dim=[x.shape[-1] for x in self.inputs], hidden_dim=8, dropout=0.1)

    def test_projection_matches_pseudoinverse_and_handles_degenerate_exposures(self):
        size = self.inputs[2][:, -1, :1].double()
        ind = self.industry.double()
        for x, s, z in (
            (ind, size, self.label.double()),
            (ind, ind @ torch.arange(ind.shape[1], dtype=ind.dtype)[:, None], self.label.double()),
            (ind, size, torch.zeros_like(size)),
            (ind[:1], size[:1], self.label[:1].double()),
        ):
            with self.subTest(n=len(z)):
                z.requires_grad_()
                common = _common_target(z, x, s)
                design = torch.cat([x, s], dim=1)
                reference = design @ (torch.linalg.pinv(design) @ z)
                torch.testing.assert_close(common, reference)
                self.assertFalse(common.requires_grad)
                torch.testing.assert_close(design.T @ (z - common), torch.zeros(design.shape[1], 1).double())

    def test_joint_losses_and_scalar_score_use_normal_trainer_dispatch(self):
        size_index = Const.Factor.RISK.style.index('size')
        design = torch.cat([self.industry, self.inputs[2][:, -1, size_index, None]], dim=1)
        common = design @ (torch.linalg.pinv(design) @ self.label)
        batch = BatchInput(self.inputs, self.label, None, torch.zeros(self.n, 2, dtype=torch.long),
                           torch.ones(self.n, dtype=torch.bool), np.array([20240102]), np.arange(self.n))
        initial_stock_scores = []
        for variant in ('single', 'auxiliary', 'decomposed'):
            with self.subTest(variant=variant):
                torch.manual_seed(83)
                params = dict(self.params, variant=variant)
                model = AlgoModule.get_nn('astgnn_base', params).train()
                data = BatchData(batch, BatchOutput(model(self.inputs)))
                stock = data.output.other['pred_stock']
                initial_stock_scores.append(stock.detach().clone())
                losses = LossFunction({'mse': {}}, model).losses(data)
                expected_stock = self.label - common if variant == 'decomposed' else self.label
                torch.testing.assert_close(losses['stock_mse'], F.mse_loss(stock, expected_stock))
                if variant == 'single':
                    self.assertEqual(set(losses), {'stock_mse'})
                else:
                    predicted_common = data.output.other['pred_common']
                    torch.testing.assert_close(losses['common_mse'], F.mse_loss(predicted_common, common))
                    torch.testing.assert_close(design @ (torch.linalg.pinv(design) @ predicted_common),
                                               predicted_common, atol=2e-6, rtol=1e-5)
                expected_score = stock + data.output.other['pred_common'] if variant == 'decomposed' else stock
                torch.testing.assert_close(data.output.pred, expected_score)
                before = model.get_parameter('encoder.gru.weight_ih_l0').detach().clone()
                torch.stack(list(losses.values())).sum().backward()
                for name, parameter in model.named_parameters():
                    assert parameter.grad is not None, name
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                torch.optim.Adam(model.parameters()).step()
                self.assertFalse(torch.equal(before, model.get_parameter('encoder.gru.weight_ih_l0')))
                model.eval()
                reloaded = AlgoModule.get_nn('astgnn_base', params, state_dict=model.state_dict())
                pred, outputs = reloaded(self.inputs)
                torch.testing.assert_close(pred, model(self.inputs)[0])
                order = torch.randperm(self.n)
                shuffled, other = reloaded([x[order] for x in self.inputs])
                torch.testing.assert_close(shuffled, pred[order])
                torch.testing.assert_close(other['pred_stock'], outputs['pred_stock'][order])
        for stock in initial_stock_scores[1:]:
            torch.testing.assert_close(stock, initial_stock_scores[0])

    def test_common_head_uses_peer_states_while_stock_head_uses_only_own_inputs(self):
        model = AlgoModule.get_nn('astgnn_base', dict(self.params, variant='decomposed'))
        score, output = model(self.inputs)
        changed = [x.clone() for x in self.inputs]
        changed[0][4] += 3.0  # Stocks 0 and 4 belong to the same industry.
        new_score, new_output = model(changed)
        torch.testing.assert_close(output['score_stock'][0], new_output['score_stock'][0])
        self.assertFalse(torch.allclose(output['pred_common'][0], new_output['pred_common'][0]))
        torch.testing.assert_close(new_score[0] - score[0], new_output['pred_common'][0] - output['pred_common'][0])
