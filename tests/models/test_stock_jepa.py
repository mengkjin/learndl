"""Exercise daily JEPA through the model factory, schedule, metrics and optimizer."""
from __future__ import annotations

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from src.proj import Logger
from src.res.algo import AlgoModule
from src.res.algo.nn.model.stock_jepa import StockJEPA
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.config.config import ModelConfig
from src.res.model.execution.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics

__all__ = []


def _schedule(variant: str, **overrides) -> ModelConfig:
    return ModelConfig(schedule_name=f'stock_jepa/stock_jepa_{variant}', stage=0, resume=0, selection=0,
                       short_test=False, override=overrides, vb_level='never')


def _batch(n: int = 72) -> BatchInput:
    # Synthetic adjusted prices with an independent sequence for future sessions.
    batch = BatchInput.random(n, 121, 6)
    batch.x = (0.02 * torch.randn(n, 121, 6)).exp()
    batch.kwargs = {
        'jepa_prior': torch.randn(n, 16),
        'jepa_future': (0.02 * torch.randn(n, 21, 6)).exp(),
    }
    return batch


class StockJEPATest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)

    def test_schedule_variants_and_project_loss(self):
        for variant in ('supervised', 'direct', 'anchor', 'dual', 'no_revision'):
            with self.subTest(variant=variant):
                cfg = _schedule(variant)
                self.assertEqual(cfg.model_module, 'stock_jepa')
                self.assertEqual(cfg.labels, ['std_lag1_10'])
                self.assertEqual(cfg.seq_lens, {'day': 121})
                self.assertEqual(cfg.seq_steps, {'day': 1})
                self.assertFalse(any(cfg.input_data_prenorm['day'].values()))
                self.assertEqual(cfg.input_verify_x_max_nan_ratio, 0.05)
                self.assertEqual(cfg.criterion_loss, {'mse': {}})
                self.assertEqual(cfg.trainer_optimizer['name'], 'AdamW')
                self.assertEqual(cfg.trainer_learn_rate['base'], 0.001)
                self.assertEqual(cfg.submodels, ['best'])
                self.assertEqual((cfg.skip_horizon, cfg.Param['train.dataloader.purge_horizon']), (22, 21))
                params, = cfg.model_param
                self.assertEqual(params['variant'], variant)
                net = AlgoModule.get_nn(cfg.model_module, params | {'input_dim': 6}).train()
                metrics = TrainerMetrics(cfg)
                metrics.bind_model_metrics(net, params)
                batch = _batch()
                expected = {'mse'}
                if variant in ('supervised', 'direct'):
                    del batch.kwargs['jepa_prior']
                else:
                    expected.add('loss_anchor')
                if variant == 'supervised':
                    del batch.kwargs['jepa_future']
                else:
                    expected.update(('loss_spread', 'loss_revision'))
                output = BatchOutput(net(batch.x, **batch.kwargs))
                self.assertEqual(output.pred.shape, (len(batch), 1))
                self.assertTrue(torch.isfinite(output.hidden).all())
                if variant == 'no_revision':
                    self.assertTrue(output.hidden[:, -64:].eq(0).all())
                metrics.calculate('train', 0, BatchData(batch, output))
                bm = metrics.batch_metrics
                self.assertEqual(set(bm.losses), expected)
                self.assertTrue(torch.isfinite(bm.total_loss))
                Optimizer(net, cfg).backward(bm)
                for name, param in net.named_parameters():
                    if param.requires_grad:
                        assert param.grad is not None, name
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                    else:
                        self.assertIsNone(param.grad)
                net.eval()
                batch.kwargs.pop('jepa_future', None)
                with torch.no_grad():
                    pred, extra = net(batch)
                    self.assertEqual(set(extra), {'hidden'})
                    self.assertTrue(torch.isfinite(pred).all())
                    restored = AlgoModule.get_nn(cfg.model_module, params | {'input_dim': 6},
                                                 state_dict=net.state_dict())
                    torch.testing.assert_close(restored(batch)[0], pred, rtol=0, atol=0)

    def test_temporal_config_guards(self):
        for key, value, reason in (
            ('train.dataloader.sample_method', 'both_shuffle', 'sequential'),
            ('input.data.prenorm.day.divlast', True, 'prenorm'),
            ('input.sequence.lens', {'day': 120}, '121'),
            ('input.sequence.steps', {'day': 2}, 'daily'),
            ('train.skip_horizon', 21, 'future path'),
            ('train.dataloader.purge_horizon', 20, 'future path'),
            ('train.trainer.transfer', True, 'EMA'),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                _schedule('anchor', **{key: value})

    def test_targets_are_isolated_and_horizon_masks_are_causal(self):
        batch = _batch()
        net = AlgoModule.get_nn('stock_jepa', {'input_dim': 6, 'variant': 'dual', 'dropout': 0.}).train()
        assert isinstance(net, StockJEPA) and net.teacher is not None
        future = batch.kwargs['jepa_future'].requires_grad_()
        pred, out = net(batch)
        z, observed = net._targets(future)
        self.assertTrue(observed.all())
        batch.y.fill_(torch.nan)
        perturbed = future.detach().clone()
        perturbed[:, 6:] = torch.nan
        batch.kwargs['jepa_future'] = perturbed
        pred2, out2 = net(batch)
        z2, observed2 = net._targets(perturbed)
        torch.testing.assert_close(pred, pred2, rtol=0, atol=0)
        torch.testing.assert_close(out['hidden'], out2['hidden'], rtol=0, atol=0)
        torch.testing.assert_close(z[:, 0], z2[:, 0], rtol=0, atol=0)
        self.assertTrue(observed2[:, 0].all())
        self.assertFalse(observed2[:, 1].any())
        self.assertFalse(torch.equal(out['loss_revision'], out2['loss_revision']))
        self.assertFalse(z.requires_grad)
        perturbed[:] = torch.nan
        _, missing = net(batch)
        self.assertEqual(float(missing['loss_revision'].detach()), 0.)
        self.assertEqual(float(missing['loss_anchor'].detach()), 0.)
        del batch.kwargs['jepa_future']
        with self.assertRaisesRegex(ValueError, 'target path'):
            net(batch)
        net.eval()
        with patch.object(net.teacher, 'forward', side_effect=AssertionError('inference used teacher')):
            torch.testing.assert_close(net(batch)[0], pred, rtol=0, atol=0)

    def test_gradient_partition_and_one_ema_update(self):
        batch, cfg = _batch(), _schedule('anchor')
        net = AlgoModule.get_nn('stock_jepa', {'input_dim': 6, 'ema_decay': 0.9}).train()
        assert isinstance(net, StockJEPA) and net.teacher is not None and net.ema_mapper is not None
        self.assertFalse(net.teacher.training or net.ema_mapper.training)
        before = deepcopy(net.state_dict())
        pred, extra = net(batch)
        for loss, expected in ((pred.square().mean(), {'probe'}), (extra['loss_anchor'], {'mapper'}),
                               (extra['loss_revision'], {'encoder', 'revision'})):
            net.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
            self.assertEqual({k.split('.')[0] for k, p in net.named_parameters() if p.grad is not None}, expected)
        for name, value in net.state_dict().items():
            torch.testing.assert_close(before[name], value, rtol=0, atol=0)
        optimizer = Optimizer(net, cfg)
        net.zero_grad(set_to_none=True)
        (extra['loss_anchor'] + extra['loss_revision']).backward()
        with patch.object(optimizer.optimizer, 'step', side_effect=RuntimeError('skipped')):
            with self.assertRaisesRegex(RuntimeError, 'skipped'):
                optimizer.step()
        for name, value in net.state_dict().items():
            torch.testing.assert_close(before[name], value, rtol=0, atol=0)
        optimizer.step()
        for target, online in (('teacher', 'encoder'), ('ema_mapper', 'mapper')):
            changed = False
            for name, param in getattr(net, target).named_parameters():
                old = before[f'{target}.{name}']
                new = net.state_dict()[f'{online}.{name}']
                torch.testing.assert_close(param, old.lerp(new, .1), rtol=0, atol=1e-7)
                changed |= not torch.equal(old, param)
            self.assertTrue(changed)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_full_date_cuda(self):
        """Include AdamW state initialization and an already-warm full-date backward."""
        cfg = _schedule('dual')
        params, = cfg.model_param
        net = AlgoModule.get_nn(cfg.model_module, params | {'input_dim': 6}, device='cuda').train()
        optimizer = Optimizer(net, cfg)
        metrics = TrainerMetrics(cfg)
        metrics.bind_model_metrics(net, params)
        torch.cuda.reset_peak_memory_stats()
        batch = _batch(6000).to(torch.device('cuda'))
        for step in range(2):
            out = BatchOutput(net(batch))
            metrics.calculate('train', step, BatchData(batch, out))
            self.assertTrue(torch.isfinite(metrics.batch_metrics.total_loss))
            optimizer.backward(metrics.batch_metrics)
            metrics.batch_metrics.collect()
            metrics.batch_metrics.close()
        torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        Logger.stdout(f'{torch.cuda.get_device_name()} dual JEPA 6000 stocks, peak {allocated:.3f} GiB allocated, '
                      f'{reserved:.3f} GiB reserved', vb_level=0)
        self.assertLess(allocated, 20.0)
