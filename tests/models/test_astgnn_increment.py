"""Regression checks for the gated recent-state readout in daily GRU satellites."""
from __future__ import annotations

import io
import unittest

import torch

from src.res.algo import AlgoModule
from src.res.algo.nn.model.gnn import Astgnn

__all__ = []


class AstgnnIncrementTest(unittest.TestCase):
    def test_recent_change_formula(self):
        net = AlgoModule.get_nn('astgnn', dict(input_dim=6, hidden_dim=8, alpha_contrast_days=5))
        assert isinstance(net, Astgnn) and net.alpha_contrast_gate is not None
        with torch.no_grad():
            net.alpha_contrast_gate.copy_(torch.linspace(-1., 1., 8))
        states = torch.randn(2, 10, 8)
        last = states[:, -1]
        expected = last + net.alpha_contrast_gate.tanh() * (last - states[:, 4:9].mean(dim=1))
        states[:, :4] += 100
        torch.testing.assert_close(net._alpha_state(states), expected)
        torch.testing.assert_close(net._alpha_state(last[:, None]), last)
        torch.testing.assert_close(net._alpha_state(states[:, -2:]),
                                   last + net.alpha_contrast_gate.tanh() * (last - states[:, -2]))

    def test_zero_initialization_trainability_and_reload(self):
        for split in (False, True):
            with self.subTest(split=split):
                params = dict(input_dim=[6, 10], hidden_dim=8, beta_num=3, alpha_num=4,
                              ab_split_input=split, variant='no_graph')
                torch.manual_seed(42)
                original = AlgoModule.get_nn('astgnn', params).eval()
                assert isinstance(original, Astgnn)
                self.assertNotIn('alpha_contrast_gate', original.state_dict())
                torch.manual_seed(42)
                extended = AlgoModule.get_nn('astgnn', dict(params, alpha_contrast_days=5)).eval()
                assert isinstance(extended, Astgnn) and extended.alpha_contrast_gate is not None
                inputs = [torch.randn(16, 12, dim) for dim in (6, 10)]
                base_pred, base_factors = original(inputs)
                pred, factors = extended(inputs)
                torch.testing.assert_close(pred, base_pred)
                for key, value in base_factors.items():
                    torch.testing.assert_close(factors[key], value)
                pred.square().mean().backward()
                gradient = extended.alpha_contrast_gate.grad
                assert gradient is not None
                self.assertTrue(torch.isfinite(gradient).all() and gradient.abs().max() > 0)
                torch.optim.SGD([extended.alpha_contrast_gate], lr=1).step()
                changed, changed_factors = extended(inputs)
                self.assertFalse(torch.equal(changed, base_pred))
                for key in ('betas', 'betas_peer'):
                    torch.testing.assert_close(changed_factors[key], base_factors[key])
                saved = io.BytesIO()
                torch.save(extended.state_dict(), saved)
                saved.seek(0)
                fresh = AlgoModule.get_nn('astgnn', dict(params, alpha_contrast_days=5)).eval()
                fresh.load_state_dict(torch.load(saved, weights_only=True), strict=True)
                torch.testing.assert_close(fresh(inputs)[0], changed)

    def test_matched_graph_init_and_rng(self):
        params = dict(input_dim=6, hidden_dim=12, alpha_num=4, beta_num=3)
        states = torch.randn(32, 9, 6)
        outputs = []
        for variant in ('no_graph', 'gated_graph'):
            torch.manual_seed(42)
            net = AlgoModule.get_nn('astgnn', dict(params, variant=variant)).train()
            outputs.append(net(states))
        torch.testing.assert_close(outputs[1], outputs[0], atol=0, rtol=0)

    def test_graph_penalty_and_probes_in_training(self):
        from unittest.mock import MagicMock

        from src.res.model.callback.specific.astgnn import AstgnnStandardizedReturnDiagnostics

        torch.manual_seed(123)
        inputs = torch.randn(32, 9, 6)
        targets = torch.randn(32, 2)
        params = dict(input_dim=6, hidden_dim=12, alpha_num=4, beta_num=3,
                      variant='gated_graph', loss_graph_gate_lamb=.01)
        net = AlgoModule.get_nn('astgnn', params)
        assert isinstance(net, Astgnn)
        graph = net.gated_graph
        assert graph is not None and graph.gate is not None
        optimizer = torch.optim.Adam(net.parameters(), lr=.01)
        cb = MagicMock()
        cb.model.persist_net.return_value = net
        cb.trainer.batch_idx = 0
        cb.batch_input.y = targets
        net.train()
        for step in range(2):
            AstgnnStandardizedReturnDiagnostics.on_train_batch_start(cb)
            pred, factors = net(inputs)
            losses = net.loss(pred, targets, **factors)
            cb.metrics.batch_metrics.losses = losses
            AstgnnStandardizedReturnDiagnostics.on_batch_backward_before(cb)
            self.assertIn('joint_aux_cos_mse', str(cb.logger.stdout.call_args))
            self.assertIn('effective_neighbors', str(cb.logger.stdout.call_args))
            self.assertFalse(graph.capture_next)
            self.assertGreaterEqual(graph.probe['effective_neighbors'], 1.)
            self.assertLessEqual(graph.probe['effective_neighbors'], len(inputs))
            self.assertEqual(graph.probe['graph_gate'], graph.gate.item())
            self.assertEqual(graph.probe['neighbor_to_local_norm'] == 0., step == 0)
            torch.testing.assert_close(losses['graph_gate_l2'], .01 * graph.gate.square())
            torch.testing.assert_close(torch.autograd.grad(losses['graph_gate_l2'], graph.gate, retain_graph=True)[0],
                                       .02 * graph.gate)
            optimizer.zero_grad()
            torch.stack(list(losses.values())).sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            assert graph.query is not None and graph.query.weight.grad is not None
            self.assertEqual(torch.count_nonzero(graph.query.weight.grad).item() == 0, step == 0)
            optimizer.step()
        cb.trainer.batch_idx = 1
        AstgnnStandardizedReturnDiagnostics.on_train_batch_start(cb)
        self.assertFalse(graph.capture_next)
        net.eval()
        graph.capture_next = True
        net(inputs[:1])
        self.assertEqual(graph.probe['neighbor_to_local_norm'], 0.)
        self.assertEqual(graph.probe['effective_neighbors'], 0.)
        reloaded = AlgoModule.get_nn('astgnn', params, state_dict=net.state_dict())
        torch.testing.assert_close(reloaded(inputs), net(inputs))

    def test_paired_fit_seed_is_independent_of_previous_dates(self):
        from unittest.mock import MagicMock

        from src.res.model.runtime.trainer.base_trainer import BaseTrainer

        trainer = MagicMock()
        trainer.config.special = {'paired_fit_seed': True}
        trainer.config.random_seed = 42
        trainer.model_num = 0

        def streams(date: int, count: int):
            trainer.model_date = date
            trainer._paired_fit_stream = 0
            trainer.config.set_random_seed.reset_mock()
            for _ in range(count):
                BaseTrainer._seed_paired_fit_stream(trainer)
            return [call.args[0] for call in trainer.config.set_random_seed.call_args_list]

        first = streams(20240102, 3)
        self.assertEqual(len(set(first)), 3)
        second = streams(20240202, 3)
        self.assertTrue(set(first).isdisjoint(second))
        streams(20240102, 7)
        self.assertEqual(streams(20240202, 3), second)
        trainer.config.special = {}
        self.assertEqual(streams(20240202, 2), [])

    def test_increment_worklist_and_readout_sources(self):
        import yaml

        from src.proj import PATH
        from src.res.model.runtime.config import ModelConfig
        from src.res.model.workflow import worklists
        from src.res.model.workflow.worklist_state import WorklistState

        merged, _, errors = worklists.load()
        self.assertFalse(errors)
        archived = PATH.sched_worklists / 'archive' / 'astgnn_day_increment.yaml'
        entries = WorklistState.entries(yaml.safe_load(archived.read_text()))
        fits = ['neu10', 'res10', 'neu10_delta5', 'res10_delta5', 'z5_control', 'z5_gate', 'z5_gate_l2']
        readouts = ['base', 'z5', *fits]
        self.assertEqual(list(entries),
                         [f'astgnn/astgnn_day_inc_{key}' for key in fits] +
                         [f'gru_increment/gru2_inc_{key}' for key in readouts])
        for i, (reference, opts) in enumerate(entries.items()):
            cfg = ModelConfig(schedule_name=reference, stage=opts['stage'], resume=0, selection=0,
                              short_test=False, lifecycle_options=opts.get('lifecycle', {}), vb_level='never')
            if i < len(fits):
                self.assertEqual((opts['stage'], opts['lifecycle']), (0, {'mode': 'sparse', 'step': 2}))
                if fits[i].startswith('z5'):
                    self.assertTrue(cfg.special['paired_fit_seed'])
                    self.assertEqual((cfg.random_seed, cfg.max_epoch, cfg.weight_scheme('fit')), (42, 200, 'equal'))
                    self.assertEqual(cfg.labels, ['y_raw5@rtn_lag1_5', 'rtn_lag1_20'])
                    params = cfg.algo_config.params[0]
                    self.assertEqual(params['variant'], 'no_graph' if fits[i] == 'z5_control' else 'gated_graph')
                    self.assertEqual(params['loss_graph_gate_lamb'], .01 if fits[i] == 'z5_gate_l2' else 0.)
            else:
                key = readouts[i-len(fits)]
                sources = ['model_pred@gru@gru_day_new_best@2@0@best@pred.0']
                if key != 'base':
                    other = 'astgnn_day_z5_no_graph' if key == 'z5' else f'astgnn_day_inc_{key}'
                    sources.append(f'model_pred@astgnn@{other}@1@0@best@pred.0')
                self.assertEqual((opts['stage'], cfg.requires_fit, cfg.input_final_types), (2, False, sources))
                self.assertEqual(cfg.input_final_weights, [1.] if key == 'base' else [.8, .2])

        selected = {name: item['options'] for name, item in merged['_sources'].items()
                    if item['path'].endswith('astgnn_day_z5_gate_l2_retry.yaml')}
        fit = 'astgnn_day_inc_z5_gate_l2'
        readout = 'gru2_inc_z5_gate_l2'
        self.assertEqual(list(selected), [fit, readout])
        self.assertFalse(selected[fit]['resume'])
        self.assertNotIn('resume_build', selected[fit])
        self.assertEqual(selected[fit]['lifecycle'], {'mode': 'sparse', 'step': 2})
        self.assertEqual((selected[readout]['stage'], selected[readout]['after']), (2, fit))

    def test_retry_rebinds_gate_penalty_without_resetting_model_history(self):
        from unittest.mock import MagicMock

        from src.res.model.runtime.config import ModelConfig
        from src.res.model.runtime.metric.trainer_metrics import TrainerMetrics
        from src.res.model.runtime.trainer.base_trainer import BaseTrainer

        config = ModelConfig(schedule_name='astgnn_day_inc_z5_gate_l2', stage=0, resume=0, selection=0,
                             short_test=False, vb_level='never')
        params = dict(config.algo_config.params[0], input_dim=6, alpha_num=4, beta_num=3)
        old = AlgoModule.get_nn('astgnn', params)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        new = AlgoModule.get_nn('astgnn', params, device=device)
        assert isinstance(old, Astgnn) and isinstance(new, Astgnn)
        old_graph, new_graph = old.gated_graph, new.gated_graph
        assert old_graph is not None and old_graph.gate is not None
        assert new_graph is not None and new_graph.gate is not None
        with torch.no_grad():
            old_graph.gate.fill_(.25)
            new_graph.gate.fill_(.5)
        actual_metrics = TrainerMetrics(config)
        metrics = MagicMock(wraps=actual_metrics)
        metrics.bind_model_metrics(old, params)
        trainer = MagicMock()
        trainer.model.net = old
        trainer.model.complete_model_param = params
        trainer.model.new_model.side_effect = lambda: setattr(trainer.model, 'net', new)
        trainer.metrics = metrics
        metrics.new_attempt = MagicMock()
        BaseTrainer.new_attempt(trainer, 'attempt')
        metrics.new_model.assert_not_called()
        metrics.new_attempt.assert_called_once()
        pred, factors = new(torch.randn(32, 5, 6, device=device))
        loss_fn = actual_metrics.loss_function
        self.assertIs(loss_fn.net, new)
        self.assertIs(actual_metrics.accuracy_function.net, new)
        losses = loss_fn.components['net_specific'].calculator(pred, torch.randn(32, 2, device=device), **factors)
        assert isinstance(losses, dict)
        loss = losses['graph_gate_l2']
        gradient, = torch.autograd.grad(loss, new_graph.gate, retain_graph=True)
        torch.testing.assert_close(gradient, torch.tensor(.01, device=device))
        total = actual_metrics.aggregator.total_loss(losses)
        self.assertEqual(total.device, pred.device)
        total.backward()
        self.assertEqual(loss.device, pred.device)
        self.assertIsNone(old_graph.gate.grad)
        assert new_graph.gate.grad is not None
        self.assertTrue(torch.isfinite(new_graph.gate.grad).all())
