"""Model-owned phase policies and training-mode regression checks."""
from __future__ import annotations

import unittest
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.proj import Const
from src.res.algo import AlgoModule
from src.res.algo.nn.model.astgnn_base import AstgnnBase
from src.res.algo.nn.phase import PhaseContext, PhaseSpec
from src.res.model.runtime.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.runtime.metric.functions import LossFunction


class ModelTrainingPhaseTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        n = 16
        industry = F.one_hot(torch.arange(n) % 4, 5).float()
        style = torch.randn(n, 5, len(Const.Factor.RISK.style))
        self.inputs = [torch.randn(n, 5, 6), industry[:, None], style]
        self.label = torch.randn(n, 1)
        self.label = (self.label - self.label.mean()) / self.label.std()
        design = torch.cat([industry, style[:, -1, Const.Factor.RISK.style.index('size'), None]], dim=1)
        self.common = design @ (torch.linalg.pinv(design) @ self.label)
        self.batch = BatchInput(self.inputs, self.label, None, torch.zeros(n, 2, dtype=torch.long),
                                torch.ones(n, dtype=torch.bool), np.array([20240102]), np.arange(n))

    def network(self, variant: str, state_dict: dict[str, torch.Tensor] | None = None) -> AstgnnBase:
        params = dict(input_dim=[x.shape[-1] for x in self.inputs], hidden_dim=8, dropout=0.4,
                      variant=variant, common_weight=0.25)
        return cast(AstgnnBase, AlgoModule.get_nn('astgnn_base', params, state_dict=state_dict))

    def test_component_supervision_freezing_and_joint_reentry(self):
        all_parts = {'project', 'encoder', 'stock_head', 'industry_head', 'size_head'}
        for variant in ('auxiliary', 'decomposed'):
            net = self.network(variant)
            optim = torch.optim.AdamW(net.parameters(), lr=0.01)
            criterion = LossFunction({'mse': {}}, net)
            stock_target = self.label if variant == 'auxiliary' else self.label - self.common
            for phase, active in (
                ('common', all_parts - {'stock_head'}),
                ('stock', {'stock_head'}),
                ('joint', all_parts),
                ('common', all_parts - {'stock_head'}),
            ):
                with self.subTest(variant=variant, phase=phase):
                    net.set_phase(phase)
                    self.assertTrue(all(p.grad is None for p in net.parameters()))
                    net.set_phase(phase)
                    net.eval()
                    self.assertFalse(any(m.training for m in net.modules()))
                    net.train()
                    for name, module in net.named_children():
                        self.assertTrue(all(m.training == (name in active) for m in module.modules()))
                    before = {k: p.detach().clone() for k, p in net.named_parameters()}
                    pred, outputs = net(self.inputs)
                    stock, common = outputs['pred_stock'], outputs['pred_common']
                    torch.testing.assert_close(pred, stock if variant == 'auxiliary' else stock + common)
                    if phase == 'stock':
                        torch.testing.assert_close(outputs['hidden'], net(self.inputs)[1]['hidden'])
                    data = BatchData(self.batch, BatchOutput((pred, outputs)))
                    losses = criterion.losses(data)
                    valid = criterion.losses(data, dataset='valid')
                    expected = {}
                    if phase != 'common':
                        expected['stock_mse'] = F.mse_loss(stock, stock_target)
                    if phase != 'stock':
                        weight = net.common_weight if phase == 'joint' else 1.
                        expected['common_mse'] = weight * F.mse_loss(common, self.common)
                    torch.testing.assert_close(losses, expected)
                    torch.testing.assert_close(valid, expected)
                    torch.stack(list(losses.values())).sum().backward()
                    optim.step()
                    changed = set()
                    for name, parameter in net.named_parameters():
                        part = name.split('.')[0]
                        self.assertEqual(parameter.requires_grad, part in active)
                        self.assertEqual(parameter.grad is not None, part in active)
                        if not torch.equal(before[name], parameter):
                            changed.add(part)
                    self.assertEqual(changed, active)

    def test_training_modes_across_validation_and_nested_submodule_selection(self):
        net = self.network('auxiliary')
        norm = nn.BatchNorm1d(6)
        extra = nn.Sequential(norm, nn.Dropout(0.8))
        net.add_module('extra', extra)
        net.train_only(net.stock_head)
        net.eval().train()
        self.assertFalse(norm.training)
        self.assertFalse(extra[1].training)
        x = self.inputs[0][:, 0]
        torch.testing.assert_close(extra(x), extra(x))
        self.assertEqual(int(norm.get_buffer('num_batches_tracked')), 0)
        net.train_only(norm)
        net.eval().train()
        self.assertTrue(norm.training)
        self.assertFalse(extra[1].training)
        extra(x)
        self.assertEqual(int(norm.get_buffer('num_batches_tracked')), 1)
        net.eval()
        net.train_all()
        self.assertFalse(any(m.training for m in net.modules()))
        net.train()
        self.assertTrue(all(m.training for m in net.modules()))
        with self.assertRaises(ValueError):
            net.train_only()
        with self.assertRaises(ValueError):
            net.train_only(self.network('single').stock_head)

    def test_unconfigured_and_loaded_networks_keep_the_original_joint_objective(self):
        single = self.network('single')
        self.assertEqual(single.phase_specs(), {})
        with self.assertRaises(ValueError):
            single.set_phase('common')
        for variant in ('auxiliary', 'decomposed'):
            net = self.network(variant)
            specs = net.phase_specs()
            self.assertEqual(set(specs), {'common', 'stock', 'joint'})
            self.assertTrue(specs['stock'].requires_previous)
            self.assertEqual([name for name, spec in specs.items() if spec.can_finish], ['joint'])
            with self.assertRaises(ValueError):
                net.set_phase('unknown')
            original = net(self.inputs)
            expected = net.loss(original[0], self.label, **original[1])
            self.assertEqual(set(expected), {'common_mse', 'stock_mse'})
            net.set_phase('stock')
            reloaded = self.network(variant, net.state_dict())
            self.assertIsNone(reloaded.phase)
            self.assertTrue(all(p.requires_grad for p in reloaded.parameters()))
            torch.testing.assert_close(original, reloaded(self.inputs))
            net.set_phase('joint')
            torch.testing.assert_close(expected, net.loss(original[0], self.label, **original[1]))

    def test_context_snapshots_and_defaults(self):
        metrics = {'valid.rankic': 0.07}
        context = PhaseContext('joint', 2, metrics, metrics, 1, (metrics,), False)
        metrics['valid.rankic'] = 100.
        self.assertFalse(self.network('decomposed').phase_ready(context))
        for snapshot in (context.metrics, context.best_metrics, context.history[0]):
            self.assertEqual(snapshot['valid.rankic'], 0.07)
            with self.assertRaises(TypeError):
                cast(dict[str, float], snapshot)['valid.rankic'] = 100.
        with self.assertRaises(ValueError):
            PhaseSpec('valid.rankic', patience=0)
        with self.assertRaises(ValueError):
            PhaseSpec('valid.rankic', min_delta=float('nan'))
