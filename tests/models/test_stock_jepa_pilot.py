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
from src.res.model.core.batch import BatchData, BatchInput, BatchOutput
from src.res.model.data.data_module import DataModule
from src.res.model.config.config import ModelConfig
from src.res.model.execution.optimizer import Optimizer
from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics

__all__ = []


def _config(variant: str, year: int = 2024) -> ModelConfig:
    cfg = ModelConfig(
        schedule_name=f'stock_jepa/stock_jepa_{variant}', stage=0, resume=0, selection=0,
        short_test=False, training_mode='full', vb_level='never',
        override={
            'input.filter.secid': None if variant == 'rank' else 'first.512',
            'input.filter.date': f'{year - 2}0101~{year}1129',
            'model.beg_date': year * 10000 + 902, 'model.end_date': year * 10000 + 1031, 'model.window': 200,
            'train.max_epoch': 5, 'train.dataloader.shuffle_option': 'static', 'env.mem_storage': True,
        },
    )
    cfg.device = Device(policy='cpu_only')
    return cfg


class StockJEPAPilot(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(PATH, 'model', root))
        self.enterContext(patch.object(PATH, 'model_nn', root / 'nn'))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @skipUnless(os.getenv('LEARNDL_JEPA_PILOT') == '1', 'requires local day and y blocks')
    def test_one_node(self):
        # One anchor batch has the union of inputs for all five original experiments.
        self._compare('anchor', 2024, [(v, None) for v in ('supervised', 'direct', 'no_revision', 'anchor', 'dual')])

    @skipUnless(os.getenv('LEARNDL_JEPA_RANK_PILOT') == '1', 'requires local day and y blocks')
    def test_rank_ablation(self):
        for year in (2022, 2023, 2024):
            with self.subTest(year=year):
                self._compare('rank', year, [('rank', .1), ('rank', 0.)])

    def _compare(self, source: str, year: int, cases: list[tuple[str, float | None]]) -> None:
        """Keep fits in memory, choose by validation RankIC and score the untouched dates."""
        data = DataModule(_config(source, year), use_data='fit', vb_level='never').load_data()
        node, = data.model_date_list
        params, = data.config.model_param
        data.setup('fit', param=params, model_date=node)
        training = list(data.train_dataloader())
        validation = list(data.val_dataloader())
        data.setup('test', param=params, model_date=node)
        held_out = list(data.test_dataloader())
        horizon = data.config.skip_horizon
        self.assertLess(int(CALENDAR.td(training[-1].date0, horizon - 1)), validation[0].date0)
        self.assertLess(int(CALENDAR.td(validation[-1].date0, horizon)), int(node))
        self.assertLess(int(node), held_out[0].date0)
        for batches in (training, validation, held_out):
            Logger.stdout(f'{batches[0].date0}..{batches[-1].date0} dates={len(batches)} '
                          f'stocks={min(map(len, batches))}..{max(map(len, batches))}', vb_level=0)

        for variant, weight in cases:
            cfg = _config(variant, year)
            cfg.update_data_param(data.datas.x)
            params, = cfg.model_param
            if weight is not None:
                params = params | {'jepa_weight': weight}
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
            test_ic = rank_ic(held_out)
            top = []
            with torch.no_grad():
                for batch in held_out:
                    label = batch.y[:, 0]
                    observed = torch.isfinite(label)
                    scores = net(batch)[0][:, 0][observed]
                    y = label[observed]
                    z = (y - y.mean()) / y.std().clamp_min(1e-6)
                    top.append(z[scores.topk(math.ceil(.05 * len(y))).indices].mean().item())
            self.assertTrue(all(map(math.isfinite, top)))
            Logger.stdout(f'{variant} {weight=} best={selected} valid={peak:.6f} test={test_ic:.6f} '
                          f'top5_z={mean(top):.6f}', vb_level=0)
