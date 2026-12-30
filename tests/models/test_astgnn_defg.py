"""Daily ASTGNN auxiliary targets, equal-weight graph and matched worklist budgets."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.proj import PATH, Const
from src.res.algo import AlgoModule
from src.res.algo.nn.model.astgnn_base import AstgnnBase, _common_target
from src.res.algo.nn.model.gnn import Astgnn
from src.res.model.callback import ConsolidateCallBack
from src.res.model.callback.fit import BadAttemptRetrain
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.ops.scheduling import worklists

__all__ = []


class AstgnnControlsTest(unittest.TestCase):
    def test_active_heads_targets_and_freezing(self):
        torch.manual_seed(8)
        industry = F.one_hot(torch.arange(12) % 3, 4).float()
        style = torch.randn(12, 5, len(Const.Factor.RISK.style))
        size = style[:, -1, Const.Factor.RISK.style.index('size'), None]
        size.add_(3.)
        inputs = [torch.randn(12, 5, 6), industry[:, None], style]
        z = torch.randn(12, 1)
        z = (z - z.mean()) / z.std()
        for component, design in [('industry', industry), ('size', size - size.mean())]:
            with self.subTest(component=component):
                params = dict(input_dim=[x.size(-1) for x in inputs], hidden_dim=8,
                              variant='auxiliary', common_component=component)
                net = AlgoModule.get_nn('astgnn_base', params)
                assert isinstance(net, AstgnnBase)
                self.assertEqual(net.industry_head is not None, component == 'industry')
                self.assertEqual(net.size_head is not None, component == 'size')
                projection = design @ torch.linalg.pinv(design)
                target = projection @ z
                torch.testing.assert_close(_common_target(z, industry, size, component), target)
                for phase in ('common', 'stock', 'joint'):
                    net.set_phase(phase)
                    net.train()
                    self.assertEqual(net.encoder.training, phase != 'stock')
                    pred, extra = net(inputs)
                    torch.testing.assert_close(pred, extra['pred_stock'])
                    common = extra['pred_common']
                    torch.testing.assert_close(projection @ common, common)
                    losses = net.loss(pred, z, **extra)
                    if phase != 'stock':
                        torch.testing.assert_close(losses['common_mse'], F.mse_loss(common, target))
                    if phase != 'common':
                        torch.testing.assert_close(losses['stock_mse'], F.mse_loss(pred, z))
                    torch.stack(list(losses.values())).sum().backward()
                    for name, p in net.named_parameters():
                        expected = phase == 'joint' or (phase == 'stock') == name.startswith('stock_head.')
                        self.assertEqual(p.requires_grad, expected)
                        self.assertEqual(p.grad is not None, expected)
                restored = AlgoModule.get_nn('astgnn_base', params, state_dict=net.state_dict())
                torch.testing.assert_close(restored.eval()(inputs)[0], net.eval()(inputs)[0])
        for n in (1, 12):
            actual = _common_target(z[:n], industry[:n], torch.ones(n, 1), 'size')
            torch.testing.assert_close(actual, torch.zeros_like(z[:n]))

    def test_uniform_gated_neighbors(self):
        params = dict(input_dim=6, hidden_dim=8, alpha_num=4, beta_num=3, variant='gated_graph')
        torch.manual_seed(11)
        original = AlgoModule.get_nn('astgnn', params)
        torch.manual_seed(11)
        params['graph_aggregation'] = 'uniform'
        net = AlgoModule.get_nn('astgnn', params)
        assert isinstance(net, Astgnn)
        graph = net.gated_graph
        assert graph is not None and graph.gate is not None
        for name, p in net.named_parameters():
            self.assertNotRegex(name, r'beta_net\.1\.(query|key)\.')
            torch.testing.assert_close(p, original.get_parameter(name))
        with torch.no_grad():
            graph.gate.fill_(.7)
        for n in (1, 2, 11):
            x = torch.randn(n, 3)
            weights = (1 - torch.eye(n)) / max(n - 1, 1)
            torch.testing.assert_close(graph.adjacency(x), weights)
            graph.capture_next = True
            y = graph(x)
            torch.testing.assert_close(y, graph.output(x + .7 * (weights @ graph.value(x))))
            self.assertEqual(graph.probe['effective_neighbors'], n - 1)
            order = torch.randperm(n)
            torch.testing.assert_close(graph(x[order]), y[order])
            if n > 1:
                y.square().mean().backward()
                self.assertIsNotNone(graph.gate.grad)
                self.assertIsNotNone(graph.value.weight.grad)
        restored = AlgoModule.get_nn('astgnn', params, state_dict=net.state_dict())
        x = torch.randn(11, 5, 6)
        torch.testing.assert_close(restored.eval()(x), net.eval()(x))

    def test_worklist_uses_fixed_independent_fits(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, subdir in [('model', 'models'), ('model_nn', 'models/nn'), ('lc_machine', 'local')]:
            self.enterContext(patch.object(PATH, key, root / subdir))
        self.enterContext(patch.object(ModelPath, 'log_operation'))
        merged, _, errors = worklists.load()
        self.assertFalse(errors)
        sources = [s for s in merged['_sources'].values() if s['path'].endswith('/astgnn_day_base_defg.yaml')]
        self.assertEqual([s['reference'] for s in sources], [f'astgnn/astgnn_day_base_{k}' for k in 'defg'])
        for source, component in zip(sources, ('both', 'industry', 'size', None), strict=True):
            opts = source['options']
            self.assertEqual(opts['lifecycle'], {'mode': 'sparse', 'step': 2})
            self.assertEqual((opts['stage'], opts['resume'], opts['short_test'], opts['force']), (0, False, False, False))
            self.assertNotIn('after', opts)
            cfg = start_model(ModelConfig(schedule_name=source['reference'], stage=0, resume=0, selection=0,
                                          short_test=False, lifecycle_options=opts['lifecycle'], vb_level='never'))
            self.assertTrue(cfg.base_path.base.is_relative_to(root))
            self.assertEqual(cfg.queue_of_stages, ['data', 'fit', 'test'])
            self.assertEqual((cfg.window, cfg.max_epoch, cfg.fitting_step, cfg.random_seed), (2400, 80, 5, 42))
            self.assertEqual((cfg.special['paired_fit_seed'], cfg.transfer_training), (True, False))
            self.assertEqual((cfg.weight_scheme('fit'), cfg.label_normalization), ('equal', 'standardize_first'))
            self.assertEqual(cfg.sample_method, 'sequential')
            self.assertEqual(cfg.submodels, ['best'])
            callbacks = ConsolidateCallBack(cfg).callbacks
            names = [type(cb).__name__ for cb in callbacks]
            self.assertNotIn('EarlyStoppage', names)
            self.assertIn('FullEpochBudget', names)
            retry = next(cb for cb in callbacks if isinstance(cb, BadAttemptRetrain))
            self.assertEqual((retry.max_attempt, retry.max_nan_redo), (0, 0))
            params, = cfg.model_param
            if component is None:
                self.assertEqual((cfg.model_module, params['variant'], params['graph_aggregation']),
                                 ('astgnn', 'gated_graph', 'uniform'))
                self.assertEqual(params['loss_graph_gate_lamb'], 0.)
                self.assertEqual(cfg.labels, ['y_raw5@rtn_lag1_5', 'rtn_lag1_20'])
                self.assertIn('AstgnnStandardizedReturnDiagnostics', names)
            else:
                self.assertEqual((cfg.model_module, params['variant'], params['common_component']),
                                 ('astgnn_base', 'auxiliary', component))
                self.assertEqual(cfg.labels, ['y_raw5@rtn_lag1_5'])
            if component in ('industry', 'size'):
                self.assertIn('PhaseController', names)
                self.assertEqual(cfg.training_phases, [
                    {'name': 'common', 'max_epochs': 16, 'patience': None},
                    {'name': 'stock', 'max_epochs': 32, 'patience': None},
                    {'name': 'joint', 'max_epochs': 32, 'patience': None, 'lr_multiplier': .2},
                ])
            else:
                self.assertEqual(cfg.training_phases, [])
