"""Exercise V3 matching, masking, loss isolation and memory-saving execution."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from src.proj import Logger, Proj
from src.res.algo import AlgoModule
from src.res.algo.nn.model.stock_jepa_v3 import StockJEPAV3
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.config.config import ModelConfig
from src.res.model.training.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics
from src.res.model.workflow.worklist_state import WorklistState
from src.res.model.workflow.worklists import load

__all__ = []


def _config(name='stock_jepa_v3', **override):
    return ModelConfig(schedule_name=f'stock_jepa/{name}', stage=0, resume=0, selection=0,
                       short_test=False, vb_level='never', override=override)


def _model(**params) -> StockJEPAV3:
    net = AlgoModule.get_nn('stock_jepa_v3', params)
    assert isinstance(net, StockJEPAV3)
    return net


def _batch(n=27) -> BatchInput:
    b = BatchInput.random(n, 126, 40)
    b.y[-1] = torch.nan
    b.kwargs = dict(jepa_prior=torch.randn(n, 16), jepa_future=torch.randn(n, 21, 40),
                    jepa_path=torch.randn(n, 20, 3) * .01, jepa_valid=torch.ones(n, 21, dtype=torch.bool))
    return b


class StockJEPAV3Test(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)

    def test_worklist_and_effective_variants(self):
        with patch('src.res.model.workflow.worklists.git_time', return_value=1):
            doc, _, errors = load(automatic=True)
        self.assertFalse(errors)
        sources = {k: v for k, v in doc['_sources'].items() if Path(v['path']).name == 'jepa_v3.yaml'}
        variants = ['top', 'no_jepa', 'history', 'prior', 'revision', 'peers']
        self.assertEqual(list(sources), ['stock_jepa_v3'] + [f'stock_jepa_v3_{v}' for v in variants[1:]])
        paths = set()
        for (name, source), variant in zip(sources.items(), variants, strict=True):
            opts = source['options']
            self.assertEqual(source['reference'], f'stock_jepa/{name}')
            self.assertEqual(opts['lifecycle'], {'mode': 'sparse', 'step': 4})
            self.assertEqual((opts['stage'], opts['resume'], opts['short_test'], opts['force']), (0, False, False, False))
            self.assertEqual((opts['start'], opts['end']), (20170103, 20261216))
            with patch.object(Proj, 'version', '0.7.99'):
                self.assertIn('0.8.0', str(WorklistState.wait_reason(doc, name, opts)))
            with patch.object(Proj, 'version', '0.8.0'):
                self.assertIsNone(WorklistState.wait_reason(doc, name, opts))
            cfg = _config(name)
            paths.add(cfg.base_path.base)
            cfg.parser_stage(cfg.options.stage)
            self.assertEqual(cfg.queue_of_stages, ['data', 'fit', 'test'])
            self.assertTrue(cfg.special['paired_fit_seed'])
            self.assertEqual((cfg.window, cfg.max_epoch, cfg.random_seed), (1000, 18, 42))
            self.assertEqual(cfg.model_param[0]['variant'], variant)
            self.assertTrue(cfg.callback_kwargs['ActivationCheckpointing']['enabled'])
            net = _model(**cfg.model_param[0])
            for phase in cfg.training_phases:
                net.set_phase(phase['name'])
                net.train()
                b = _batch()
                score, outputs = net(b)
                losses = net.loss(score, b.y, **outputs)
                if net.use_jepa and phase['name'] == 'representation':
                    self.assertEqual(set(losses), {'loss_jepa'})
                elif net.use_top and phase['name'] == 'refine':
                    self.assertEqual(set(losses), {'mse', 'top_5pct', 'top_1pct'})
                else:
                    self.assertEqual(set(losses), {'mse'})
                sum(losses.values(), score.new_zeros(())).backward()
                for key, p in net.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None, key
                        self.assertTrue(p.grad.isfinite().all(), key)
                    else:
                        self.assertIsNone(p.grad)
        self.assertEqual(len(paths), 6)

    def test_config_guards(self):
        for key, value in [('model.labels', ['std_lag1_20']), ('train.skip_horizon', 21),
                           ('train.dataloader.purge_horizon', 20), ('input.sequence.lens', {'day': 120}),
                           ('train.phases', [{'name': 'readout', 'max_epochs': 2}])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                _config(**{key: value})

    def test_targets_and_causal_scores(self):
        net = _model()
        net.set_phase('representation')
        net.eval()
        b = _batch()
        b.kwargs['jepa_valid'][0, 12] = False
        b.kwargs['jepa_valid'][1, 0] = False
        future, path, valid = (b.kwargs[k] for k in ('jepa_future', 'jepa_path', 'jepa_valid'))
        target, mask = net._targets(future, path, valid)
        self.assertEqual(mask[0].sum().item(), 38)
        self.assertFalse(mask[1].any())
        score, outputs = net(b)
        future[0, 12:] = torch.nan
        path[0, 11:] = torch.nan
        torch.testing.assert_close(net._targets(future, path, valid), (target, mask))
        future.zero_()
        path.zero_()
        changed, extras = net(b)
        torch.testing.assert_close(changed, score)
        torch.testing.assert_close(extras['hidden'], outputs['hidden'])
        self.assertFalse(torch.equal(extras['loss_jepa'], outputs['loss_jepa']))
        valid.fill_(False)
        self.assertEqual(net(b)[1]['loss_jepa'].item(), 0)
        net.set_phase('readout')
        with patch.object(net.teacher, 'forward', side_effect=AssertionError('unexpected future input')):
            torch.testing.assert_close(net(b)[0], score)
        net.set_phase('representation')
        net.train()
        with self.assertRaisesRegex(ValueError, 'future'):
            net(b.x, jepa_prior=b.kwargs['jepa_prior'])

    def test_gradients_metrics_and_teacher(self):
        cfg = _config()
        net = _model()
        net.set_phase('representation')
        net.train()
        metrics = TrainerMetrics(cfg)
        metrics.bind_model_metrics(net, cfg.model_param[0])
        b = _batch()
        for name in ('jepa_prior', 'jepa_path', 'jepa_future'):
            b.kwargs[name].requires_grad_()
        old = next(net.teacher.parameters()).clone()
        metrics.calculate('train', 0, BatchData(b, BatchOutput(net(b))))
        step = metrics.batch_metrics
        self.assertEqual(set(step.losses), {'loss_jepa'})
        self.assertEqual(set(step.accuracies), {'revision_r2', 'return_r2', 'coverage', 'revision_cos',
                                                 'risk_r2', 'change_r2', 'rank_r2', 'embedding_r2'})
        self.assertEqual(step.accuracies['coverage'], 1.)
        Optimizer(net, cfg).backward(step)
        torch.testing.assert_close(next(net.teacher.parameters()),
                                   old.lerp(next(net.encoder.daily.parameters()), 1 - net.ema_decay))
        for name in ('jepa_prior', 'jepa_path', 'jepa_future'):
            self.assertIsNone(b.kwargs[name].grad)
        step.collect()
        step.close()

    def test_chunking_and_recomputation(self):
        b = _batch()
        net = _model(chunk_size=9)
        net.set_phase('representation')
        net.train()
        rng = torch.get_rng_state()
        original = net(b)
        original[1]['loss_jepa'].backward()
        other = _model(chunk_size=9)
        other.load_state_dict(net.state_dict(), strict=True)
        other.set_activation_checkpointing(True)
        other.set_phase('representation')
        other.train()
        torch.set_rng_state(rng)
        result = other(b)
        result[1]['loss_jepa'].backward()
        torch.testing.assert_close(original, result)
        for p, q in zip(net.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)
        torch.testing.assert_close(net.state_dict(), other.state_dict())
        net.eval()
        other.eval()
        other.chunk_size = 99
        with torch.no_grad():
            torch.testing.assert_close(net(b), other(b), atol=2e-6, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_full_date_cuda(self):
        cfg = _config()
        net = _model().cuda()
        metrics = TrainerMetrics(cfg)
        metrics.bind_model_metrics(net, cfg.model_param[0])
        torch.cuda.reset_peak_memory_stats()
        b = _batch(6000).to(torch.device('cuda'))
        for phase in net.phase_specs():
            net.set_phase(phase)
            net.train()
            optimizer = Optimizer(net, cfg)
            for idx in range(2):
                metrics.calculate('train', idx, BatchData(b, BatchOutput(net(b))))
                step = metrics.batch_metrics
                self.assertTrue(step.total_loss.isfinite())
                optimizer.backward(step)
                step.collect()
                step.close()
        peak = torch.cuda.max_memory_allocated() / 2**30
        Logger.stdout(f'V3 peak allocated {peak:.3f} GiB', vb_level=0)
        self.assertLess(peak, 21.)
