"""Schedules, masked histories, checkpointing and end-to-end batch tests for HTM."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data import DataBlock
from src.data.preprocess.ht_master.reader import positions
from src.proj import CALENDAR, DB, PATH
from src.res.algo import AlgoModule
from src.res.algo.nn.model.ht_master import HuataiMaster
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.data.data_module import DataModule
from src.res.model.config.config import ModelConfig
from src.res.model.execution.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics
from src.res.model.core.model_path import ModelPath
from src.res.model.data.module_data import ModuleData
from src.shared.numeric.ht_master import COLUMNS, MISSING, WINDOWS

__all__ = []

_NAMES = ('pv1', 'pv5', 'pv20', 'a158_gru', 'a158_master', 'mf93_gru', 'mf93_master', 'f64_gru', 'f64_master')


def _config(variant: str, **overrides) -> ModelConfig:
    return ModelConfig(schedule_name=f'ht_master/htm_{variant}', stage=0, resume=0,
                       selection=0, short_test=False, override=overrides, vb_level='never')


class HTMTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, subdir in [('model', 'models'), ('model_nn', 'models/nn'), ('lc_machine', 'local'),
                            ('minibatch', 'batches')]:
            self.enterContext(patch.object(PATH, key, root / subdir))
        self.enterContext(patch.object(ModelPath, 'log_operation'))

    def test_nine_schedules(self):
        for variant in _NAMES:
            with self.subTest(variant=variant):
                cfg = _config(variant)
                param, = cfg.model_param
                key = param['dataset']
                self.assertEqual(key, 'ht'+variant.split('_')[0])
                n, length, width = 67, WINDOWS[key][0], len(COLUMNS[key])
                x = torch.randn(n, length, width)
                x[0, :-1] = MISSING
                x[1, -1, 1:] = MISSING
                streams = [x] if key.startswith('htpv') else [x, torch.randn(1, length, 84)]
                params = param | {'input_dim': [s.shape[-1] for s in streams], 'query_chunk': 24}
                net = AlgoModule.get_nn('ht_master', params)
                y = torch.randn(n, 1)
                y[0] = torch.nan
                batch = BatchInput(streams, y, None, torch.zeros(n, 2, dtype=torch.long),
                                   torch.ones(n, dtype=torch.bool), np.array([20240102]), np.arange(n))
                net.train()
                assert isinstance(net, HuataiMaster)
                net.set_activation_checkpointing(True)
                metrics = TrainerMetrics(cfg).new_in_test_mode(net, params)
                metrics.batch_metrics.collect()
                metrics.batch_metrics.close()
                out = BatchOutput(net(batch.x))
                self.assertTrue(out.pred.isfinite().all())
                metrics.calculate('train', 0, BatchData(batch, out))
                expected = -torch.corrcoef(torch.stack([out.pred[1:, 0], y[1:, 0]]))[0, 1]
                torch.testing.assert_close(metrics.batch_metrics.losses['neg_ic'], expected)
                Optimizer(net, cfg).backward(metrics.batch_metrics)
                loaded = AlgoModule.get_nn('ht_master', params, state_dict=net.state_dict()).eval()
                with torch.no_grad():
                    perm = torch.randperm(n)
                    torch.testing.assert_close(loaded([x[perm], *streams[1:]] if len(streams)>1 else x[perm])[0],
                                               net.eval()(batch.x)[0][perm], atol=2e-5, rtol=1.e-4)

    def test_gate_and_peer_modes(self):
        preset, = _config('a158_master').model_param
        x = torch.randn(25, 10, 158)
        x[:, :2] = MISSING
        market = torch.randn(1, 10, 84)
        for gate in ('linear', 'none', 'attention'):
            for peer_mode in ('dense', 'latent'):
                params = preset | {'input_dim': [158, 84], 'query_chunk': 8,
                                   'gate': gate, 'peer_mode': peer_mode}
                net = AlgoModule.get_nn('ht_master', params).eval()
                with torch.no_grad():
                    y = net([x, market])[0]
                    other = market.clone()
                    other[:, :2] = 1000
                    torch.testing.assert_close(y, net([x, other])[0])
                    self.assertTrue(y.isfinite().all())
                    if gate == 'none':
                        torch.testing.assert_close(y, net([x, -market])[0])
                    else:
                        self.assertFalse(torch.equal(y, net([x, -market])[0]))
                    if peer_mode == 'dense':
                        full = AlgoModule.get_nn('ht_master', params | {'query_chunk': 99},
                                                 state_dict=net.state_dict()).eval()
                        torch.testing.assert_close(y, full([x, market])[0])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires a CUDA GPU')
    def test_cuda_full_cross_section(self):
        from src.proj import Logger

        for variant in ('a158_master', 'f64_master', 'pv1'):
            cfg = _config(variant)
            params, = cfg.model_param
            key = params['dataset']
            width, tokens = len(COLUMNS[key]), WINDOWS[key][0]
            streams = [torch.randn(5500, tokens, width, device='cuda')]
            if not key.startswith('htpv'):
                streams.append(torch.randn(1, tokens, 84, device='cuda'))
            params = params | {'input_dim': [s.size(-1) for s in streams]}
            net = AlgoModule.get_nn('ht_master', params).cuda().train()
            assert isinstance(net, HuataiMaster)
            net.set_activation_checkpointing(True)
            torch.cuda.reset_peak_memory_stats()
            pred = net(streams if len(streams) > 1 else streams[0])[0]
            net.loss(pred, torch.randn_like(pred))['neg_ic'].backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            Logger.stdout(f'HTM CUDA {variant} checkpointed peak {peak:.2f} GiB')
            self.assertLess(peak, 20.)
            del net, pred, streams

    def test_months(self):
        dates = np.array([20240102,20240131,20240222,20240229,20240301,20240304])
        idx = positions('htf64', dates)
        self.assertEqual(idx[4, -3:].tolist(), [1,3,4])
        torch.testing.assert_close(idx[:5], positions('htf64', dates[:5]))

    def test_pv_loader(self):
        dates = CALENDAR.range(20180101, 20230228)
        n = 55
        stocks = np.arange(n)

        def read(src, key, date, **kwargs):
            raw = np.full((n, 6), date % 100, dtype=np.float32)
            frame = pd.DataFrame(raw, columns=list(COLUMNS[key]))
            frame.insert(0, 'secid', stocks)
            return frame

        target = DataBlock(torch.randn(n, len(dates), 1, 1), stocks, dates, ['std_lag1_10'])
        self.enterContext(patch.object(DB, 'load', side_effect=read))
        self.enterContext(patch.object(ModuleData, 'target_start_end', return_value=(dates[0], dates[-1])))
        self.enterContext(patch.object(ModuleData, 'load_preprocess_block', return_value=target))
        node = int(dates[-4])
        cfg = _config('pv20', **{'model.beg_date': node, 'model.end_date': int(dates[-1])})
        cfg.process_parser()
        data = DataModule(cfg, vb_level='never').load_data()
        params, = cfg.model_param
        data.setup('test', params, node)
        batch = data.loader_dict['test'][-1]
        self.assertEqual(batch.x.shape, (n, 24, 6))
        self.assertEqual(batch.x[0,:,0].tolist(), (dates[-461::20] % 100).tolist())
        net = AlgoModule.get_nn('ht_master', params)
        self.assertTrue(net(batch)[0].isfinite().all())

    def test_loader(self):
        dates = CALENDAR.range(20180101, 20230228)
        n = 55
        stocks = np.arange(n)
        def read(src, key, date, **kwargs):
            self.assertEqual(src, 'exposure')
            raw = np.full((n, len(COLUMNS[key])), date % 100, dtype=np.float32)
            if date != dates[-1]:
                raw[0] = np.nan
            frame = pd.DataFrame(raw, columns=list(COLUMNS[key]))
            frame.insert(0, 'secid', stocks)
            return frame
        target = DataBlock(torch.randn(n-1, len(dates), 1, 1), stocks[1:], dates, ['std_lag1_20'])
        context = DataBlock(torch.randn(1, len(dates), 1, 84), [0], dates, np.arange(84))
        self.enterContext(patch.object(DB, 'load', side_effect=read))
        self.enterContext(patch.object(ModuleData, 'target_start_end', return_value=(dates[0], dates[-1])))
        self.enterContext(patch.object(ModuleData, 'load_special_block', return_value=context))
        self.enterContext(patch.object(ModuleData, 'load_preprocess_block', return_value=target))
        node = int(dates[-5])
        cfg = _config('f64_gru', **{'model.beg_date':node, 'model.end_date':int(dates[-1])})
        cfg.process_parser()
        data = DataModule(cfg, vb_level='never').load_data()
        params, = cfg.model_param
        self.assertEqual(params['input_dim'], [64,84])
        data.setup('fit', params, node)
        self.assertEqual(len(data.loader_dict['valid']), 240)
        data.setup('test', params, node)
        batch = data.loader_dict['test'][-1]
        self.assertEqual(batch.x[0].shape, (n,12,64))
        self.assertTrue((batch.x[0][0,:-1] == MISSING).all())
        self.assertTrue(batch.y[0].isnan().all())
        torch.testing.assert_close(batch.x[1][0], context.values[0,positions('htf64',dates)[-1],0])
