"""Full Stock JEPA phase isolation, causal ridge restoration and GPU budget checks."""
from __future__ import annotations

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from src.data.preprocess.jepa_ridge import ExpandingRidge
from src.proj import Logger
from src.res.algo import AlgoModule
from src.res.algo.nn.model.stock_jepa_full import StockJEPAFull
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.config.config import ModelConfig
from src.res.model.execution.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics

__all__ = []


def _batch(n: int = 24) -> BatchInput:
    batch = BatchInput.random(n, 126, 40)
    batch.kwargs = {
        'jepa_prior': torch.randn(n, 16),
        'jepa_future': torch.randn(n, 21, 40),
        'jepa_valid': torch.arange(n) % 4 != 0,
    }
    return batch


def _config() -> ModelConfig:
    return ModelConfig(schedule_name='stock_jepa/stock_jepa_full', stage=0, resume=0,
                       selection=0, short_test=False, vb_level='never')


def _model(*, device: str = 'cpu', **params) -> StockJEPAFull:
    net = AlgoModule.get_nn('stock_jepa_full', params, device=device)
    assert isinstance(net, StockJEPAFull)
    return net


class StockJEPAFullTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)

    def test_training_phases_and_metrics(self):
        cfg = _config()
        net = _model()
        self.assertEqual([p['name'] for p in cfg.training_phases], ['representation', 'readout'])
        self.assertEqual(net.phase_specs()['representation'].monitor, 'valid.loss_jepa')
        self.assertEqual(net.phase_specs()['readout'].monitor, 'valid.rankic')
        metrics = TrainerMetrics(cfg)
        metrics.bind_model_metrics(net, cfg.model_param[0])
        batch = _batch()
        batch.y[::3] = torch.nan
        batch.kwargs['jepa_future'].requires_grad_()
        net.set_phase('representation')
        net.train()
        self.assertFalse(net.teacher.training or net.ema_mapper.training or net.readout.training)
        old = deepcopy(net.state_dict())
        out = BatchOutput(net(batch))
        self.assertEqual(out.hidden.shape, (len(batch), 312))
        self.assertFalse(out.pred.requires_grad or out.hidden.requires_grad)
        metrics.calculate('train', 0, BatchData(batch, out))
        step = metrics.batch_metrics
        self.assertEqual(set(step.losses), {'loss_jepa'})
        self.assertTrue(torch.isfinite(step.total_loss))
        torch.testing.assert_close(net.state_dict(), old, rtol=0, atol=0)
        Optimizer(net, cfg).backward(step)
        self.assertIsNone(batch.kwargs['jepa_future'].grad)
        self.assertEqual(net.updates.item(), 1)
        for name, param in net.named_parameters():
            if param.requires_grad:
                assert param.grad is not None
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            else:
                self.assertIsNone(param.grad)
        for source, target in (('encoder', 'teacher'), ('mapper', 'ema_mapper')):
            for name, value in getattr(net, source).named_parameters():
                key = f'{target}.{name}'
                expected = old[key].lerp(value, 1 - net.ema_decay)
                torch.testing.assert_close(net.state_dict()[key], expected, rtol=0, atol=1e-7)
        step.collect()
        step.close()

        net.eval()
        with torch.no_grad():
            valid = BatchOutput(net(batch))
            metrics.calculate('valid', 1, BatchData(batch, valid))
            self.assertEqual(set(metrics.batch_metrics.losses), {'loss_jepa'})
            _ = metrics.batch_metrics.total_loss
            metrics.batch_metrics.collect()
            metrics.batch_metrics.close()
        net.set_phase('readout')
        net.train()
        self.assertTrue(net.readout.training)
        self.assertFalse(net.encoder.training or net.mapper.training or net.revision.training)
        before = deepcopy(net.state_dict())
        with patch.object(net.teacher, 'forward', side_effect=AssertionError):
            result = BatchOutput(net(batch))
        self.assertEqual(set(result.other), {'hidden'})
        torch.testing.assert_close(result.hidden, valid.hidden)
        metrics.calculate('train', 2, BatchData(batch, result))
        step = metrics.batch_metrics
        self.assertEqual(set(step.losses), {'mse'})
        observed = batch.y.isfinite()
        torch.testing.assert_close(step.total_loss, (result.pred[observed] - batch.y[observed]).square().mean())
        Optimizer(net, cfg).backward(step)
        changed = {key.partition('.')[0] for key, value in net.state_dict().items()
                   if not torch.equal(before[key], value)}
        self.assertEqual(changed, {'readout'})
        net.set_phase('representation')
        self.assertTrue(net.encoder.training and net.revision.training and net.mapper.training)
        self.assertTrue(all(param.grad is None for param in net.parameters()))

    def test_context_masks_cover_whole_feature_groups_and_time_blocks(self):
        net = _model()
        net.set_phase('representation')
        net.train()
        history = torch.ones(96, 126, 40)
        inputs = []

        def capture(module, args):
            inputs.append(args[0].detach())

        with net.encoder.project.register_forward_pre_hook(capture), \
                net.encoder.blocks[0].register_forward_pre_hook(capture):
            net.encoder(history)
        masked, tokens = inputs
        masked = masked.reshape_as(history)
        for group in masked.split((6, 5, 5, 6, 6, 12), -1):
            self.assertTrue((group == group[:, :1, :1]).all())
            self.assertTrue(group.eq(0).any() and group.eq(1).any())
        projected = tokens[:, 1:] - net.encoder.position[:, 1:]
        is_mask = torch.isclose(projected, net.encoder.mask, atol=1e-6).all(dim=2)
        self.assertTrue((is_mask.reshape(96, 2, 9).sum(-1) == 3).all())

    def test_no_future_or_reference_enters_forecast(self):
        batch = _batch()
        ridge = ExpandingRidge()
        ridge.update(torch.randn(8, 42, 28), torch.randn(42, 12), torch.rand(8, 42) + 5,
                     torch.randn(42) * .01, torch.ones(8, 42, dtype=torch.bool))
        reference = ridge.snapshot()
        packed = reference.pack()
        net = _model()
        with self.assertRaisesRegex(ValueError, 'archived'):
            net(batch.x)
        net.set_phase('representation')
        net.train()
        state = torch.get_rng_state()
        score, extra = net(batch)
        torch.set_rng_state(state)
        score2, extra2 = net(batch, jepa_reference=packed)
        torch.testing.assert_close(score, score2, rtol=0, atol=0)
        torch.testing.assert_close(extra, extra2, rtol=0, atol=0)
        net(batch, jepa_reference=packed + 1)
        torch.testing.assert_close(net.reference, packed.float(), rtol=0, atol=0)

        net.eval()
        with torch.no_grad():
            baseline = BatchOutput(net(batch))
            batch.y.fill_(torch.nan)
            batch.kwargs['jepa_future'][~batch.kwargs['jepa_valid']] = torch.nan
            masked = BatchOutput(net(batch))
            torch.testing.assert_close(baseline['loss_jepa'], masked['loss_jepa'])
            batch.kwargs['jepa_future'].zero_()
            changed = BatchOutput(net(batch))
            torch.testing.assert_close(baseline.hidden, changed.hidden, rtol=0, atol=0)
            torch.testing.assert_close(baseline.pred, changed.pred, rtol=0, atol=0)
            self.assertFalse(torch.equal(baseline['loss_jepa'], changed['loss_jepa']))
            batch.kwargs['jepa_valid'].fill_(False)
            self.assertEqual(BatchOutput(net(batch))['loss_jepa'].item(), 0.)

        raw = torch.randn(len(batch), 126, 40)
        raw[::3, :, 2] = torch.nan
        restored = AlgoModule.get_nn('stock_jepa_full', {}, state_dict=net.state_dict())
        with torch.no_grad(), patch.object(restored.teacher, 'forward', side_effect=AssertionError):
            pred, other = restored(raw)
            explicit = restored(reference.standardize(raw), jepa_prior=reference.prior(raw[:, -1]))
            torch.testing.assert_close((pred, other), explicit, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(pred).all())

    def test_matched_readout_control(self):
        batch = _batch()
        net = _model()
        control = _model(use_revision=False)
        control.load_state_dict(net.state_dict(), strict=True)
        full = BatchOutput(net(batch))
        baseline = BatchOutput(control(batch))
        torch.testing.assert_close(full.hidden[:, :184], baseline.hidden[:, :184])
        self.assertFalse(full.hidden[:, 184:].eq(0).all())
        self.assertTrue(baseline.hidden[:, 184:].eq(0).all())
        with self.assertRaisesRegex(ValueError, 'phase'):
            net.set_phase('joint')
        net.set_phase('representation')
        net.train()
        with self.assertRaisesRegex(ValueError, 'future'):
            net(batch.x, jepa_prior=batch.kwargs['jepa_prior'])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_full_date_cuda(self):
        """Measure two complete optimizer updates in each phase on a 6,000-stock date."""
        cfg = _config()
        net = _model(device='cuda')
        metrics = TrainerMetrics(cfg)
        metrics.bind_model_metrics(net, cfg.model_param[0])
        torch.cuda.reset_peak_memory_stats()
        batch = _batch(6000).to(torch.device('cuda'))
        for phase in ('representation', 'readout'):
            net.set_phase(phase)
            net.train()
            optimizer = Optimizer(net, cfg)
            for index in range(2):
                metrics.calculate('train', index, BatchData(batch, BatchOutput(net(batch))))
                self.assertTrue(torch.isfinite(metrics.batch_metrics.total_loss))
                optimizer.backward(metrics.batch_metrics)
                metrics.batch_metrics.collect()
                metrics.batch_metrics.close()
        torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        Logger.stdout(f'{torch.cuda.get_device_name()} full Stock JEPA 6000 stocks, peak {allocated:.3f} GiB '
                      f'allocated, {reserved:.3f} GiB reserved', vb_level=0)
        self.assertLess(allocated, 20.)
