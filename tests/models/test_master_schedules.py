"""Exercise MASTER schedules, point-in-time peer selection and the training interfaces."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data import DataBlock
from src.data.preprocess.alpha158 import load_alpha158_rows
from src.data.preprocess.core import TRADE_FEAT
from src.proj import CALENDAR, DB, Logger, PATH
from src.res.algo import AlgoModule
from src.res.algo.nn.loss.loss import Loss
from src.res.algo.nn.model.master import MASTER
from src.res.model.callback.consolidate import ConsolidateCallBack
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.data.data_module import DataModule
from src.res.model.config.config import ModelConfig
from src.res.model.execution.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics
from src.res.model.core.model_path import ModelPath
from src.res.model.data.module_data import ModuleData
from src.res.model.data.operations import DataOperator
from src.shared.numeric.qlib import ALPHA158, alpha158
from src.shared.numeric.metric import mse

__all__ = []

_VARIANTS = {
    'latent': ('latent', True, 36),
    'dense': ('dense', True, 36),
    'multiscale': ('latent', True, 60),
    'local': ('local', True, 36),
    'ungated': ('latent', False, 36),
    'alpha158': ('latent', True, 8),
    'alpha360': ('latent', True, 67),
    'ms_ungated': ('latent', False, 60),
    'ms_polar': ('latent', True, 60),
    'ms_top': ('latent', True, 60),
    'ms_softtop': ('latent', True, 60),
    'ms_capped': ('latent', True, 60),
    'ms_long': ('latent', True, 90),
    'ms_recent': ('latent', True, 60),
    'alpha360_ungated': ('latent', False, 67),
}


def _config(variant: str, **overrides) -> ModelConfig:
    return ModelConfig(schedule_name=f'master/master_day_{variant}', stage=0, resume=0,
                       selection=0, short_test=False, override=overrides, vb_level='never')


class MasterSchedulesTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, subdir in [('model', 'models'), ('model_nn', 'models/nn'), ('lc_machine', 'local'),
                            ('minibatch', 'batches')]:
            self.enterContext(patch.object(PATH, key, root / subdir))
        self.enterContext(patch.object(ModelPath, 'log_operation'))

    def test_effective_schedules_optimizer_and_reload(self):
        for name, (mode, gated, history) in _VARIANTS.items():
            with self.subTest(name=name):
                cfg = _config(name)
                self.assertEqual(cfg.labels, ['std_lag1_10'])
                alpha = name.startswith('alpha')
                feature_set = name.split('_')[0] if alpha else 'daily'
                key = {'alpha158': 'alpha158', 'alpha360': 'dayohlcv'}.get(feature_set, 'day')
                width = 158 if key == 'alpha158' else 6
                self.assertEqual(cfg.seq_lens, {key: history, 'market63': 1})
                if alpha:
                    self.assertEqual(cfg.input_verify_x_max_nan_ratio, 0)
                self.assertEqual((cfg.fitting_step, cfg.skip_horizon, cfg.Param['train.dataloader.purge_horizon']),
                                 (5, 12, 11))
                self.assertEqual(cfg.sample_method, 'sequential')
                self.assertTrue(cfg.callback_kwargs['ActivationCheckpointing']['enabled'])
                callbacks = ConsolidateCallBack(cfg).callbacks
                self.assertIn('ActivationCheckpointing', [type(cb).__name__ for cb in callbacks])
                self.assertTrue(cfg.special['paired_fit_seed'])
                self.assertEqual(cfg.trainer_optimizer['name'], 'AdamW')
                self.assertEqual(cfg.trainer_scheduler['name'], 'step')
                self.assertEqual(cfg.trainer_learn_rate['base'], 0.0003)
                params, = cfg.model_param
                self.assertEqual((params['peer_mode'], params['market_gate']), (mode, gated))
                params = params | {'input_dim': [width, 63]}
                model = AlgoModule.get_nn(cfg.model_module, params).train()
                assert isinstance(model, MASTER)
                self.assertEqual(model.history, history)
                self.assertEqual(model.feature_set, feature_set)
                self.assertEqual(model.position.size(1), {'ms_long': 22, 'ms_recent': 24}.get(name, 8 if alpha else 16))
                self.assertEqual(model.weekly_tokens, {'ms_long': 12, 'ms_recent': 4}.get(
                    name, 6 if name.startswith('ms_') or name == 'multiscale' else 0))
                n = 70
                weight_scheme = {'ms_polar': 'polar', 'ms_top': 'top'}.get(name, 'equal')
                self.assertEqual(cfg.weight_scheme('fit'), weight_scheme)
                self.assertEqual(cfg.weight_scheme('test'), 'equal')
                labels = torch.linspace(-1, 1, n).reshape(-1, 1)
                labels[0] = torch.nan
                weights = DataOperator(cfg).label_weighting(cfg.weight_scheme('fit'), labels)
                batch = BatchInput([torch.randn(n, history, width).mul_(0.02).exp_(), torch.randn(1, 1, 63)],
                                   labels, weights, torch.zeros(n, 2, dtype=torch.long),
                                   torch.ones(n, dtype=torch.bool), np.array([20240102]), np.arange(n))
                metrics = TrainerMetrics(cfg).new_in_test_mode(model, params)
                metrics.batch_metrics.collect()
                metrics.batch_metrics.close()
                output = BatchOutput(model(batch.x))
                metrics.calculate('train', 0, BatchData(batch, output))
                losses = metrics.batch_metrics.losses
                top_loss = {'ms_softtop': 'soft_topk', 'ms_capped': 'capped_soft_topk'}.get(name)
                self.assertEqual(set(losses), {'mse', top_loss} if top_loss else {'mse'})
                pred, label = output.pred[1:, 0], labels[1:, 0]
                torch.testing.assert_close(losses['mse'], mse(pred, label, None if weights is None else weights[1:, 0]))
                if top_loss:
                    expected = Loss.get(top_loss, target_ratio=0.05)(pred, label, dim=0)
                    assert isinstance(expected, torch.Tensor)
                    torch.testing.assert_close(losses[top_loss], 0.1 * expected)
                self.assertTrue(torch.isfinite(metrics.batch_metrics.total_loss))
                Optimizer(model, cfg).backward(metrics.batch_metrics)
                restored = AlgoModule.get_nn('master', params, state_dict=model.state_dict())
                with torch.no_grad():
                    torch.testing.assert_close(restored(batch)[0], model.eval()(batch.x)[0])

    def test_guard_mixed_dates_normalized_bars_and_overlapping_targets(self):
        for key, value, message in (
            ('train.dataloader.sample_method', 'train_shuffle', 'sequential'),
            ('input.sequence.lens', {'day': 36, 'market63': 2}, 'signal-date'),
            ('input.sequence.lens', {'day': 35, 'market63': 1}, '36 daily rows'),
            ('input.data.prenorm.day.divlast', True, 'unnormalized'),
            ('train.dataloader.purge_horizon', 10, 'before validation'),
            ('train.skip_horizon', 11, 'before validation'),
            ('train.label_normalization', 'standardize', 'observed'),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                _config('latent', **{key: value})

    def test_require_matching_price_and_volume_channels(self):
        with self.assertRaisesRegex(ValueError, 'dayohlcv'):
            _config('latent', feature_set='alpha158')
        with self.assertRaisesRegex(ValueError, 'requires day '):
            _config('alpha360', feature_set='daily')
        with self.assertRaisesRegex(ValueError, 'complete'):
            _config('alpha158', **{'input.verify.x.max_nan_ratio': 0.1})
        with self.assertRaisesRegex(ValueError, '8 daily rows'):
            _config('alpha158', **{'input.sequence.lens': {'alpha158': 7, 'market63': 1}})
        legacy = _config('alpha158', **{'input.data.types': 'dayohlcv+market63',
                                        'input.sequence.lens': {'dayohlcv': 68, 'market63': 1}})
        self.assertEqual(legacy.seq_lens, {'dayohlcv': 68, 'market63': 1})

    def test_alpha158_invalid_or_missing_table_fails_before_training(self):
        dates = np.array([20240102, 20240103])
        good = pd.DataFrame(np.ones((2, 158), dtype=np.float32), columns=ALPHA158)
        good.insert(0, 'secid', [10, 20])
        for bad in (good.assign(secid=[10, 10]), good.astype({'secid': 'int32'}),
                    good.astype({'KMID': 'float64'}), good.iloc[:, ::-1],
                    good.assign(KMID=np.float32(np.nan)), good.assign(RSQR5=np.float32(np.inf))):
            with self.subTest(), patch.object(DB, 'load', side_effect=[good, bad]):
                with self.assertRaisesRegex(ValueError, '20240103'):
                    load_alpha158_rows(dates)
        with patch.object(DB, 'load', side_effect=[good, pd.DataFrame()]):
            with self.assertRaisesRegex(FileNotFoundError, '20240103.*3_backfill_alpha158.py'):
                load_alpha158_rows(dates)

    def test_persisted_alpha158_matches_old_universe_scores_and_unlabeled_predictions(self):
        dates = CALENDAR.range(20230103, 20231229)[:130]
        n = 72
        stocks = np.arange(n, dtype=np.int64)
        bars = torch.randn(n, len(dates) + 60, 6).mul_(0.02).exp_()
        bars[3] = 1.  # Valid trading history, undefined correlations.
        bars[0, -68] = bars[1, -1] = bars[2, -69] = torch.nan
        eligible = torch.isfinite(bars).all(-1).unfold(1, 61, 1).all(-1)
        raw = alpha158(bars.nan_to_num(1.))
        context = DataBlock(torch.randn(1, len(dates), 1, 63), [0], dates, np.arange(63))
        target = DataBlock(torch.randn(n - 1, len(dates), 1, 1), stocks[:-1], dates, ['std_lag1_10'])

        def read(source, key, date, **kwargs):
            self.assertEqual((source, key), ('exposure', 'alpha158'))
            j = int(np.searchsorted(dates, date))
            ids = stocks[eligible[:, j].numpy()]
            # Vary row order so that a positional join across daily files fails.
            ids = np.roll(ids, j)
            frame = pd.DataFrame(raw[ids, j].numpy(), columns=ALPHA158)
            frame.insert(0, 'secid', ids)
            return frame

        calls = self.enterContext(patch.object(DB, 'load', side_effect=read))
        self.enterContext(patch.object(ModuleData, 'target_start_end', return_value=(dates[0], dates[-1])))
        self.enterContext(patch.object(ModuleData, 'load_special_block', return_value=context))
        labels = self.enterContext(patch.object(ModuleData, 'load_preprocess_block', return_value=target))
        node, last = int(dates[-5]), int(dates[-1])
        cfg = _config('alpha158', **{'model.beg_date': node, 'model.end_date': last, 'model.window': 80})
        cfg.process_parser()
        data = DataModule(cfg, vb_level='never').load_data()
        params, = cfg.model_param
        self.assertEqual(params['input_dim'], [158, 63])
        data.setup('fit', params, node)
        for split in ('train', 'valid'):
            for batch in data.loader_dict[split]:
                self.assertEqual(batch.x[0].shape[1:], (8, 158))
                self.assertTrue(batch.y[-1].isnan())
                self.assertFalse(batch.x_has_nan)
        data.setup('test', params, node)
        sample = data.get_batch_input_of_date(last)
        keep = torch.isfinite(bars[:, -68:]).all(dim=(1, 2))
        np.testing.assert_array_equal(sample.secid, stocks[keep.numpy()])
        model = AlgoModule.get_nn('master', params)
        old = AlgoModule.get_nn('master', params | {'input_dim': [6, 63]}, state_dict=model.state_dict())
        with torch.no_grad():
            expected = old([bars[keep, -68:], context.values[:, -1]])
            torch.testing.assert_close(model(sample), expected)
        self.assertEqual(calls.call_count, len(dates))
        labels.return_value = DataBlock()
        predict = DataModule(cfg, use_data='predict', vb_level='never').load_data()
        predict.setup('predict', params, node)
        forecast = predict.get_batch_input_of_date(last)
        self.assertTrue(forecast.y.isnan().all())
        np.testing.assert_array_equal(forecast.secid, sample.secid)
        torch.testing.assert_close(forecast.x, sample.x)
        self.assertEqual(calls.call_count, 2 * len(dates))

    def test_price_grid_label_missingness_split_and_replay_boundary(self):
        dates = CALENDAR.range(20230103, 20231229)
        n = 80
        stocks = np.arange(n)
        prices = torch.rand(n, len(dates), 1, 6) + 1
        prices[0, -36] = torch.nan  # A longer replay has an earlier bar available to fill this.
        labels = torch.randn(n - 1, len(dates), 1, 1)
        labels[1] = torch.nan
        bars = DataBlock(prices, stocks, dates, np.array(TRADE_FEAT))
        target = DataBlock(labels, stocks[:-1], dates, np.array(['std_lag1_10']))
        context = DataBlock(torch.ones(1, len(dates), 1, 63), np.array([0]), dates, np.arange(63))
        data = {'day': bars, 'y': target}
        self.enterContext(patch.object(ModuleData, 'target_start_end', return_value=(dates[0], dates[-1])))
        self.enterContext(patch.object(ModuleData, 'load_preprocess_block', side_effect=lambda key, **kw: data[key]))
        self.enterContext(patch.object(ModuleData, 'load_special_block', return_value=context))
        self.enterContext(patch.object(ModuleData, '_load_norms'))
        node = int(dates[-5])
        cfg = _config('latent', **{'model.beg_date': node, 'model.end_date': int(dates[-1]),
                                   'model.window': 100})
        cfg.process_parser()
        dm = DataModule(cfg, vb_level='never').load_data()
        params, = cfg.model_param
        self.assertEqual(params['input_dim'], [6, 63])
        dm.setup('fit', params, node)
        train = list(dm.loader_dict['train'])
        valid = list(dm.loader_dict['valid'])
        self.assertLess(int(CALENDAR.td(max(b.date0 for b in train), 11)), min(b.date0 for b in valid))
        self.assertLess(int(CALENDAR.td(max(b.date0 for b in valid), 11)), node)
        for batch in train + valid:
            self.assertEqual(len(batch), n)
            self.assertTrue(batch.y[[1, n - 1]].isnan().all())
        dm.setup('test', params, node)
        last = int(dates[-1])
        previous = dm.get_batch_input_of_date(last)
        self.assertNotIn(0, previous.secid)
        self.assertIn(n - 1, previous.secid)
        dm.setup('retrospective', params, node, retro_start_date=last, retro_end_date=last)
        single = dm.get_batch_input_of_date(last)
        np.testing.assert_array_equal(single.secid, previous.secid)
        torch.testing.assert_close(single.x, previous.x)
        data['y'] = DataBlock()
        predict = ModuleData.initialize(['day', 'market63'], cfg.labels, use_data='predict', vb_level='never').load()
        np.testing.assert_array_equal(predict.secid, stocks)
        self.assertTrue(predict.y.values.isnan().all())

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv('MASTER_CUDA_STOCKS'),
                         'Opt in with MASTER_CUDA_STOCKS on a CUDA host')
    def test_cuda_peak(self):
        """Full synthetic stock cross section including gradients, optimizer state and evaluation."""
        n = int(os.environ['MASTER_CUDA_STOCKS'])
        for name in ('latent', 'multiscale', 'alpha158', 'alpha360', 'dense'):
            for recompute in (False, True):
                with self.subTest(variant=name, recompute=recompute):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    self._measure_cuda(name, n, recompute)
                    torch.cuda.synchronize()
                    Logger.stdout(f'MASTER {name} n={n} checkpoint={recompute} '
                                  f'peak_allocated={torch.cuda.max_memory_allocated()} '
                                  f'peak_reserved={torch.cuda.max_memory_reserved()}', vb_level=0)

    def _measure_cuda(self, name: str, n: int, recompute: bool):
        cfg = _config(name)
        width = 158 if name == 'alpha158' else 6
        params = cfg.model_param[0] | {'input_dim': [width, 63]}
        model = AlgoModule.get_nn(cfg.model_module, params, device='cuda').train()
        assert isinstance(model, MASTER)
        model.set_activation_checkpointing(recompute)
        metrics = TrainerMetrics(cfg).new_in_test_mode(model, params)
        metrics.batch_metrics.collect()
        metrics.batch_metrics.close()
        optimizer = Optimizer(model, cfg)
        batch = BatchInput([torch.randn(n, model.history, width).mul_(0.02).exp_(), torch.randn(1, 1, 63)],
                           torch.randn(n, 1), None, torch.zeros(n, 2, dtype=torch.long),
                           torch.ones(n, dtype=torch.bool), np.array([20240102]), np.arange(n)).cuda()
        for step in range(2):
            metrics.calculate('train', step, BatchData(batch, BatchOutput(model(batch.x))))
            optimizer.backward(metrics.batch_metrics)
            metrics.batch_metrics.collect()
            metrics.batch_metrics.close()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model.eval()(batch.x)[0]).all())
