"""Regression tests for staged epoch histories and production candidate selection."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import pandas as pd
import torch
from torch import nn

from src.res.model.model_module.util.swa import SWAEnsembler, choose_swa_method, update_swa_bn
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.metric.trainer_metrics import TrainerMetrics
from src.res.model.runtime.storage.checkpoint import Checkpoint
from src.res.model.runtime.trainer.base_trainer import BaseTrainer


def _metrics(*, staged: bool = True, fast: bool = False) -> tuple[TrainerMetrics, dict[str, SWAEnsembler]]:
    config = MagicMock(spec=ModelConfig)
    config.__getitem__.return_value = fast
    config.criterion_loss = {'mse': {}}
    config.criterion_accuracy = {'spearman': {}}
    config.criterion_multilosses = {}
    config.training_phases = [{'name': name} for name in ('common', 'stock', 'joint')] if staged else []
    trainer = Mock(spec=BaseTrainer)
    trainer.config = config
    trainer.status = SimpleNamespace(stage='fit', epoch=-1, phase=0, next_attempt=0, next_redo=0,
                                     model_num=0, model_date=20210101, model_submodel='best')
    ckpt = Mock(spec=Checkpoint)
    ckpt.load.return_value = {'swa_loss_weights': {}}
    submodels: dict[str, SWAEnsembler] = {
        name: choose_swa_method(name)(ckpt) for name in ('best', 'swabest', 'swalast', 'swa')
    }
    trainer.model.submodels = submodels
    return TrainerMetrics(trainer).new_model(None, {}), submodels


def _epoch(metrics: TrainerMetrics, phase: int, score: float, *, nan: bool = False):
    status = metrics.status
    assert isinstance(status, SimpleNamespace)
    if status.phase != phase:
        status.phase = phase
        metrics.on_new_phase()
    status.epoch += 1
    metrics.on_train_epoch_start()
    for dataset in ('train', 'valid'):
        status.dataset = dataset
        metrics.new_batch(0)
        losses = {'common_mse': torch.tensor(.25), 'stock_mse': torch.tensor(.5)}
        if phase < 2:
            del losses['stock_mse' if phase == 0 else 'common_mse']
        if nan and dataset == 'train':
            losses['stock_mse'] = torch.tensor(float('nan'))
        key = 'spearman' if phase == 2 or metrics.attempt_metrics.selection_phase is None else 'auxiliary'
        metrics.batch_metrics.set_values(losses, {key: score}, torch.tensor(score))
        if dataset == 'train':
            _ = metrics.batch_metrics.total_loss
            metrics.on_train_batch_end()
        else:
            metrics.on_validation_batch_end()
    metrics.on_validation_epoch_end()


class PhaseSelectionTests(TestCase):
    def test_only_final_phase_competes_for_best_and_swa_but_all_phases_are_exported(self):
        for fast in (False, True):
            with self.subTest(fast=fast), TemporaryDirectory() as directory:
                metrics, submodels = _metrics(fast=fast)
                attempt = metrics.attempt_metrics
                metrics.aggregator.inject('loss', {'common_mse': 2.})
                _epoch(metrics, 0, .99)
                _epoch(metrics, 1, .97)
                self.assertIsNone(attempt.best_epoch())
                for method in submodels.values():
                    self.assertEqual(method.source_epochs(), [])
                _epoch(metrics, 2, .1)
                _epoch(metrics, 2, .2)
                _epoch(metrics, 2, .15)
                best = attempt.best_epoch()
                assert best is not None
                self.assertEqual((best.epoch, attempt.selection_epoch(best)), (3, 1))
                self.assertEqual(best.valid_losses, {'common_mse': .25, 'stock_mse': .5})
                self.assertEqual([r.valid_total_loss for r in attempt.epoch_metric_results],
                                 [.5, .5, .75, .75, .75])
                for name, method in submodels.items():
                    self.assertIn((3, 2), method.source_epochs(), name)
                    self.assertTrue(all(ph == 2 for _, ph in method.source_epochs()), name)
                metrics.collect_attempt()
                history = metrics.model_metrics
                self.assertIs(history.best_attempt_metrics(), best)
                history.close()
                root = Path(directory)
                with patch('src.res.model.runtime.metric.stage_metrics.Save') as save:
                    history.export(root / 'full', root / 'compact')
                full = save.dfs.call_args.args[0]['valid_batch_losses']
                self.assertEqual(full['phase'].tolist(), [0, 1, 2, 2, 2])
                summary = pd.read_excel(next((root / 'compact').glob('*.xlsx')), 'valid_epoch_losses')
                self.assertEqual(summary['batch_steps'].tolist(), [1] * 5)
                self.assertTrue(pd.isna(summary.at[0, 'stock_mse']))
                self.assertTrue(pd.isna(summary.at[1, 'common_mse']))
                self.assertEqual(summary['phase'].tolist(), [0, 1, 2, 2, 2])

    def test_incomplete_and_nan_attempts_are_retained_without_a_production_score(self):
        metrics, submodels = _metrics()
        status = metrics.status
        assert isinstance(status, SimpleNamespace)
        _epoch(metrics, 0, .95)
        metrics.collect_attempt()
        for redo in (1, 2):
            status.next_redo = redo
            status.epoch = -1
            for method in submodels.values():
                method.reset()
            metrics.new_attempt()
            _epoch(metrics, 0, .99)
            _epoch(metrics, 1, .98)
            _epoch(metrics, 2, .83 if redo == 1 else .11, nan=redo == 1)
            metrics.collect_attempt()
        history = metrics.model_metrics
        self.assertEqual(history.attempt_metric_results[:2], [None, None])
        self.assertEqual(history.best_attempt_index(), 2)
        self.assertAlmostEqual(history.best_ic, .11)

    def test_legacy_phases_keep_cross_phase_candidates(self):
        metrics, submodels = _metrics(staged=False)
        _epoch(metrics, 0, .3)
        _epoch(metrics, 1, .2)
        best = metrics.attempt_metrics.best_epoch()
        assert best is not None
        self.assertEqual((best.phase, best.epoch), (0, 0))
        self.assertEqual(submodels['best'].source_epochs(), [(0, 0)])
        self.assertEqual(submodels['swabest'].source_epochs(), [(0, 0), (1, 1)])

    def test_swa_preserves_statistics_of_frozen_batchnorm(self):
        class Branches(nn.Module):
            def __init__(self):
                super().__init__()
                self.frozen = nn.BatchNorm1d(1)
                self.active = nn.BatchNorm1d(1)

            def train(self, mode: bool = True):
                super().train(mode)
                self.frozen.eval()
                return self

            def forward(self, x):
                return self.frozen(x) + self.active(x)

        model = Branches().eval()
        assert model.frozen.running_mean is not None and model.active.running_mean is not None
        model.frozen.running_mean.fill_(5.)
        update_swa_bn([(torch.tensor([[1.], [3.]]), {})], model)
        self.assertEqual(model.frozen.running_mean.item(), 5.)
        self.assertEqual(model.active.running_mean.item(), 2.)
        self.assertFalse(model.active.training)
