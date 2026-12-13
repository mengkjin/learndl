"""Opt-in CPU replay of the small, single-node daily JEPA comparison."""
from __future__ import annotations

import math
import os
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from src.proj import CALENDAR, Logger, PATH
from src.proj.util.functional.device import Device
from src.res.algo import AlgoModule
from src.res.model.runtime import BatchData, BatchInput, BatchOutput, DataModule, ModelConfig, Optimizer, TrainerMetrics

__all__ = []


def _config(variant: str) -> ModelConfig:
    cfg = ModelConfig(
        schedule_name=f'stock_jepa/stock_jepa_{variant}', stage=0, resume=0, selection=0,
        short_test=False, training_mode='full', vb_level='never',
        override={
            'input.filter.secid': 'first.512', 'input.filter.date': '20220101~20241129',
            'model.beg_date': 20240902, 'model.end_date': 20241031, 'model.window': 200,
            'train.max_epoch': 5, 'train.dataloader.shuffle_option': 'static', 'env.mem_storage': True,
        },
    )
    cfg.device = Device(policy='cpu_only')
    return cfg


@skipUnless(os.getenv('LEARNDL_JEPA_PILOT') == '1', 'requires local day and y blocks')
class StockJEPAPilot(TestCase):
    def test_one_node(self):
        """Select by validation RankIC alone, keep fits in memory and report the held-out score."""
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(PATH, 'model', root))
        self.enterContext(patch.object(PATH, 'model_nn', root / 'nn'))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        # One anchor batch has the union of inputs for all five experiments.
        data = DataModule(_config('anchor'), use_data='fit', vb_level='never').load_data()
        node, = data.model_date_list
        params, = data.config.model_param
        data.setup('fit', param=params, model_date=node)
        training = list(data.train_dataloader())
        validation = list(data.val_dataloader())
        data.setup('test', param=params, model_date=node)
        held_out = list(data.test_dataloader())
        self.assertLess(int(CALENDAR.td(training[-1].date0, 21)), validation[0].date0)
        self.assertLess(int(CALENDAR.td(validation[-1].date0, 22)), int(node))
        self.assertLess(int(node), held_out[0].date0)
        for batches in (training, validation, held_out):
            Logger.stdout(f'{batches[0].date0}..{batches[-1].date0} dates={len(batches)} '
                          f'stocks={min(map(len, batches))}..{max(map(len, batches))}', vb_level=0)

        for variant in ('supervised', 'direct', 'no_revision', 'anchor', 'dual'):
            cfg = _config(variant)
            cfg.update_data_param(data.datas.x)
            params, = cfg.model_param
            torch.manual_seed(42)
            net = AlgoModule.get_nn(cfg.model_module, params)
            metrics = TrainerMetrics(cfg)
            metrics.bind_model_metrics(net, params)
            optimizer = Optimizer(net, cfg)

            @torch.no_grad()
            def rank_ic(rows: list[BatchInput]) -> float:
                net.eval()
                scores = [metrics.rankic_function.rankic(BatchData(b, BatchOutput(net(b)))).item() for b in rows]
                self.assertTrue(all(map(math.isfinite, scores)))
                return mean(scores)

            peak, selected, weights = -math.inf, 0, None
            for epoch in range(1, cfg.max_epoch + 1):
                net.train()
                for index, batch in enumerate(training):
                    metrics.calculate('train', index, BatchData(batch, BatchOutput(net(batch))))
                    step = metrics.batch_metrics
                    self.assertTrue(torch.isfinite(step.total_loss))
                    optimizer.backward(step)
                    step.collect()
                    step.close()
                optimizer.scheduler_step()
                score = rank_ic(validation)
                if score > peak:
                    peak, selected, weights = score, epoch, deepcopy(net.state_dict())
            assert weights is not None
            net.load_state_dict(weights, strict=True)
            Logger.stdout(f'{variant} best={selected} valid={peak:.6f} test={rank_ic(held_out):.6f}', vb_level=0)
