"""Exercise the standalone JEPA ranking schedule, gradients and teacher isolation."""
from __future__ import annotations

import unittest

import torch

from src.proj import Logger
from src.res.algo import AlgoModule
from src.res.algo.nn.model.stock_jepa_rank import StockJEPARank
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.config.config import ModelConfig
from src.res.model.execution.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics

__all__ = []


def _config(**override) -> ModelConfig:
    return ModelConfig(schedule_name='stock_jepa/stock_jepa_rank', stage=0, resume=0, selection=0,
                       short_test=False, override=override, vb_level='never')


class RankJEPATest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(71)
        self.x = (.03 * torch.randn(96, 41, 6)).exp()
        self.future = (.03 * torch.randn(96, 11, 6)).exp()

    def test_schedule_and_joint_gradients(self):
        cfg = _config()
        self.assertEqual(cfg.seq_lens, {'day': 41})
        self.assertEqual((cfg.skip_horizon, cfg.Param['train.dataloader.purge_horizon']), (12, 11))
        params, = cfg.model_param
        net = AlgoModule.get_nn(cfg.model_module, params | {'input_dim': 6}).train()
        assert isinstance(net, StockJEPARank)
        self.assertFalse(net.teacher.training)
        metrics = TrainerMetrics(cfg)
        for _ in range(2):
            metrics.bind_model_metrics(net, params)
            self.assertEqual(metrics.loss_function.components['capped_soft_topk'].lamb, .05)
        batch = BatchInput.random(96, 41, 6)
        batch.x = self.x
        batch.kwargs = {'jepa_future': self.future.requires_grad_()}
        old = next(net.teacher.parameters()).clone()
        data = BatchData(batch, BatchOutput(net(batch)))
        losses = metrics.loss_function.losses(data)
        self.assertEqual(set(losses), {'mse', 'capped_soft_topk', 'loss_jepa', 'loss_spread'})
        for key in ('mse', 'capped_soft_topk', 'loss_jepa'):
            gradients = torch.autograd.grad(losses[key], (next(net.encoder.parameters()),
                                            next(net.predictor.parameters())), retain_graph=True)
            for grad in gradients:
                self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        torch.testing.assert_close(next(net.teacher.parameters()), old)
        metrics.calculate('train', 0, data)
        Optimizer(net, cfg).backward(metrics.batch_metrics)
        self.assertIsNone(self.future.grad)
        self.assertTrue(all(p.grad is None for p in net.teacher.parameters()))
        expected = old.lerp(next(net.encoder.parameters()).detach(), 1 - net.ema_decay)
        torch.testing.assert_close(next(net.teacher.parameters()), expected, atol=0, rtol=0)
        self.assertFalse(torch.equal(expected, old))
        net.eval()
        with torch.no_grad():
            pred, extra = net(self.x)
            restored = AlgoModule.get_nn(cfg.model_module, params | {'input_dim': 6}, state_dict=net.state_dict())
            torch.testing.assert_close(restored.eval()(self.x)[0], pred, atol=0, rtol=0)
            self.assertEqual(set(extra), {'hidden'})
            self.assertEqual(extra['hidden'].shape, (96, 64))
            torch.testing.assert_close(net(self.x[:3])[0], pred[:3])

    def test_future_mask_and_observable_style_projection(self):
        net = AlgoModule.get_nn('stock_jepa_rank', {'input_dim': 6, 'dropout': 0.}).train()
        assert isinstance(net, StockJEPARank)
        self.future[0, -1, 1] = torch.nan
        self.future[1, 0, 0] = 0
        self.future[2, 4, 5] = -1
        target, good = net._targets(self.x, self.future)
        self.assertEqual(good.sum().item(), 93)
        self.assertTrue(target[:3].eq(0).all())
        reference, _ = net._targets(self.x[3:], self.future[3:])
        torch.testing.assert_close(target[3:], reference, atol=2e-5, rtol=1e-4)
        turnover = self.x[:, -20:, 5].mean(1).log()
        risk = self.x[:, -21:, 1].log().diff().std(1, correction=0).log()
        for style in (torch.ones_like(risk), turnover, risk):
            self.assertLess((target * style[:, None]).mean(0).abs().max().item(), 1e-4)
        score, out = net(self.x, jepa_future=self.future)
        self.assertGreater(out['loss_jepa'].item(), 0)
        invalid = torch.full_like(self.future, torch.nan)
        score2, out2 = net(self.x, jepa_future=invalid)
        self.assertEqual(out2['loss_jepa'].item(), 0)
        torch.testing.assert_close(score2, score, atol=0, rtol=0)
        torch.testing.assert_close(out2['hidden'], out['hidden'], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, 'T[+]11'):
            net(self.x)
        control = AlgoModule.get_nn('stock_jepa_rank', {'input_dim': 6, 'jepa_weight': 0.}).train()
        self.assertNotIn('loss_jepa', control(self.x)[1])

    def test_time_and_label_guards(self):
        for key, value in (
            ('train.dataloader.purge_horizon', 10), ('train.skip_horizon', 11),
            ('model.labels', ['std_lag1_20']), ('input.sequence.lens', {'day': 121}),
            ('train.dataloader.sample_method', 'train_shuffle'), ('train.trainer.transfer', True),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _config(**{key: value})

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_full_date_cuda(self):
        cfg = _config()
        params, = cfg.model_param
        net = AlgoModule.get_nn(cfg.model_module, params | {'input_dim': 6}, device='cuda').train()
        optimizer = Optimizer(net, cfg)
        metrics = TrainerMetrics(cfg)
        metrics.bind_model_metrics(net, params)
        torch.cuda.reset_peak_memory_stats()
        batch = BatchInput.random(6000, 41, 6)
        batch.x = (.03 * torch.randn(6000, 41, 6)).exp()
        batch.kwargs = {'jepa_future': (.03 * torch.randn(6000, 11, 6)).exp()}
        batch = batch.to(torch.device('cuda'))
        for step in range(2):
            metrics.calculate('train', step, BatchData(batch, BatchOutput(net(batch))))
            self.assertTrue(torch.isfinite(metrics.batch_metrics.total_loss))
            optimizer.backward(metrics.batch_metrics)
            metrics.batch_metrics.collect()
            metrics.batch_metrics.close()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        Logger.stdout(f'{torch.cuda.get_device_name()} JEPA Rank 6000 stocks, peak {peak:.3f} GiB', vb_level=0)
        self.assertLess(peak, 20.)
