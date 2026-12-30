"""Exercise real trainer hooks, validation, checkpoints and NN phase transitions on CPU."""
from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_post_hook

from src.proj import Const
from src.proj.bases import FittingEventType
from src.proj.util.functional.device import Device
from src.res.model.callback.fit.phase_controller import PhaseController
from src.res.model.callback.fit.retrain import BadAttemptRetrain
from src.res.model.prediction.module.nn import NNPredictor
from src.res.model.config.config import ModelConfig
from src.res.model.core.batch import BatchInput
from src.res.model.training.base_trainer import BaseTrainer, TrainerHookWrapper
from src.res.model.bindings import factories
from src.res.model.storage.deposition import Deposition


class PhaseTrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.enterContext(torch.set_grad_enabled(True))
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch('src.res.model.storage.checkpoint.PATH',
                                SimpleNamespace(checkpoint=self.directory)))
        n = 20
        x = [torch.randn(n, 4, 6), F.one_hot(torch.arange(n) % 4, 6)[:, None].float(),
             torch.randn(n, 4, len(Const.Factor.RISK.style))]
        self.dims = [v.size(2) for v in x]
        self.batch = BatchInput(x, torch.randn(n, 1), None, torch.zeros(n, 2, dtype=torch.long),
                                torch.ones(n, dtype=torch.bool), np.array([20240102]), np.arange(n))

    def trainer(self, variant='b', phases=None, retry=False, fixed_budget=False, schedule_name=None):
        override = {'train.callbacks': ['EarlyStoppage'] + (['BadAttemptRetrain'] if retry else [])}
        if fixed_budget:
            override['train.callbacks'] = ['FullEpochBudget', 'BadAttemptRetrain']
        if phases is not None:
            override['train.phases'] = phases
        config = ModelConfig(schedule_name=schedule_name or f'astgnn/astgnn_day_base_{variant}', stage=0, resume=0,
                             selection=0, short_test=False, lifecycle_options={'mode': 'sparse', 'step': 2},
                             override=override, vb_level='never')
        config.device = Device(try_cuda=False, policy='cpu_only')
        batch = self.batch
        if config.model_module == 'astgnn':
            batch = replace(batch, x=[batch.x[0], batch.x[2]], y=torch.randn(len(batch.y), 2))
            config.model_param[0].update(input_dim=[self.dims[0], self.dims[2]], hidden_dim=8,
                                         alpha_num=4, beta_num=3)
        else:
            config.model_param[0].update(input_dim=self.dims, hidden_dim=8)
        trainer = object.__new__(BaseTrainer)
        BaseTrainer.__init__(trainer, vb_level='never')
        trainer._config = config
        trainer._status = factories.components.status(trainer)
        trainer.status.stage = 'fit'
        trainer.status.model_num = 0
        trainer.status.model_date = 20240101
        trainer._data = Mock(train_dataloader=lambda: [batch], val_dataloader=lambda: [batch])
        trainer._record = Mock()
        trainer._texts = factories.components.texts(trainer)
        trainer._checkpoint = factories.components.checkpoint(trainer)
        trainer.checkpoint.memory_buffer_epochs = 1
        trainer._model = factories.components.model(trainer)
        trainer._metrics = factories.components.metrics(trainer)
        trainer._callback = factories.components.callback(trainer)
        trainer._paired_fit_stream = 0
        TrainerHookWrapper.wrap(trainer)
        self.addCleanup(TrainerHookWrapper.wrapped_records.pop, id(trainer))
        self.addCleanup(self.finish_writes, trainer)
        trainer.new_attempt('model')
        return trainer

    @staticmethod
    def finish_writes(trainer):
        for record in trainer.checkpoint.epoch_maps.values():
            record.future.result()

    def test_fixed_budget_includes_all_phases_and_no_retries(self):
        for variant in 'defg':
            with self.subTest(variant=variant):
                trainer = self.trainer(variant, fixed_budget=True)
                model = trainer.model
                assert isinstance(model, NNPredictor)
                updates = Mock(return_value=None)
                with register_optimizer_step_post_hook(updates):
                    model.fit()
                self.assertEqual(updates.call_count, 80)
                self.assertEqual((trainer.status.attempt, trainer.status.redo), (0, 0))
                rows = trainer.status.fitting_epochs.epochs[1:]
                self.assertEqual([r.details['optimizer_updates'] for r in rows], list(range(1, 81)))
                expected = [0] * 16 + [1] * 32 + [2] * 32 if variant in 'ef' else [0] * 80
                self.assertEqual([r.phase for r in rows], expected)
                self.assertEqual(model.submodels['best'].source_epochs()[0][1], expected[-1])
                self.finish_writes(trainer)

    def test_fixed_budget_rejects_a_skipped_update(self):
        trainer = self.trainer('d', fixed_budget=True)
        with patch.object(trainer.model, 'batch_backward'), self.assertRaisesRegex(
            RuntimeError, 'expected 1, observed 0',
        ):
            trainer.model.fit()

    def test_p0_one_fit_saves_exact_best_and_epoch_80(self):
        for graph in ('no_graph', 'learned', 'uniform'):
            with self.subTest(graph=graph), TemporaryDirectory() as tmp:
                trainer = self.trainer(fixed_budget=True, schedule_name=f'astgnn/astgnn_day_p0_z5_{graph}')
                model = trainer.model
                assert isinstance(model, NNPredictor)
                directory = Path(tmp)
                deposition = Deposition(trainer.config.base_path)
                trainer._deposition = deposition
                updates = Mock(return_value=None)
                with register_optimizer_step_post_hook(updates), \
                        patch.object(deposition, 'model_path', side_effect=lambda num, date, sub: directory / sub), \
                        patch.object(trainer, 'on_before_dump_model'), \
                        patch.object(trainer.config.base_path, 'snapshot', return_value=directory / 'full'), \
                        patch.object(trainer.config.base_path, 'rslt', return_value=directory / 'metrics'), \
                        patch('src.res.model.evaluation.metric.stage_metrics.Save'):
                    model.fit()
                    model.stack_model()
                    model.dump_model()
                self.assertEqual(updates.call_count, 80)
                rows = trainer.metrics.attempt_metrics.epoch_metric_results
                best = max(rows, key=lambda row: row.valid_rankic).epoch
                report = pd.read_excel(next((directory / 'metrics').glob('*.xlsx')), 'submodel_attempts')
                self.assertEqual(report['submodel'].tolist(), ['best', 'last'])
                self.assertEqual(report['anchor_epoch'].tolist(), [best, 79])
                self.assertEqual(report['attempt'].tolist(), ['Trial0-0', 'Trial0-0'])
                self.assertTrue(report['selected'].all())
                for name, index in [('best', best), ('last', 79)]:
                    self.assertEqual(model.submodels[name].source_epochs(), [(index, 0)])
                    saved = torch.load(directory / name / 'state_dict.pt', map_location='cpu', weights_only=True)
                    torch.testing.assert_close(saved, trainer.checkpoint.load(index, 0)['net'], rtol=0, atol=0)
                self.finish_writes(trainer)

    def test_real_training_and_final_candidate(self):
        for variant in ('b', 'c'):
            with self.subTest(variant=variant):
                plan = [{'name': 'common', 'max_epochs': 2}, {'name': 'stock', 'max_epochs': 1},
                        {'name': 'joint', 'max_epochs': 2, 'lr_multiplier': .2}]
                trainer = self.trainer(variant, plan)
                model, metrics = trainer.model, trainer.metrics
                assert isinstance(model, NNPredictor)
                trainer._deposition = deposition = Mock()
                with patch.object(model, 'enter_training_phase', wraps=model.enter_training_phase) as enter:
                    model.fit()
                self.assertEqual([item.args[0] for item in enter.call_args_list], ['common', 'stock', 'joint'])
                rows = metrics.attempt_metrics.epoch_metric_results
                self.assertEqual([(row.phase, row.epoch) for row in rows], [(0, 0), (0, 1), (1, 2), (2, 3), (2, 4)])
                self.assertEqual([set(row.valid_losses) for row in rows],
                                 [{'common_mse'}] * 2 + [{'stock_mse'}] + [{'stock_mse', 'common_mse'}] * 2)
                for row in rows:
                    self.assertAlmostEqual(row.valid_total_loss, sum(row.valid_losses.values()), places=5)
                self.assertEqual([record.details['phase_epoch'] for record in trainer.status.fitting_epochs.epochs[1:]],
                                 [1, 2, 1, 1, 2])
                best = metrics.attempt_metrics.best_epoch()
                assert best is not None
                self.assertEqual(best.phase, 2)
                self.assertEqual(model.submodels['best'].source_epochs(), [(best.epoch, 2)])
                self.assertAlmostEqual(model.optimizer.optimizer.param_groups[0]['lr_param'], .001)
                model.stack_model()
                deposition.stack_model.assert_called_once()
                result = metrics.model_metrics.submodel_attempts['Trial0-0', 'best']
                self.assertEqual(result['anchor_phase'], 2)
                self.assertAlmostEqual(result['score_change'], 0., places=6)
                self.finish_writes(trainer)

    def test_recall_best_does_not_rewind_or_reuse_stale_optimizer(self):
        trainer = self.trainer(phases=[
            {'name': 'common', 'max_epochs': 6, 'min_epochs': 2, 'patience': 2},
            {'name': 'stock', 'max_epochs': 1, 'optimizer': 'keep'},
            {'name': 'joint', 'max_epochs': 1, 'init_from': 'last'},
        ])
        model = trainer.model
        assert isinstance(model, NNPredictor)
        controller = next(cb for cb in trainer.callback.callbacks if isinstance(cb, PhaseController))
        original = trainer.metrics.collect_fit_epoch
        values = iter([.1, .3, .2])

        def controlled_validation():
            original()
            if trainer.status.phase == 0:
                row = trainer.metrics.attempt_metrics.latest_epoch()
                assert row is not None
                row.valid_losses['common_mse'] = next(values)

        original_enter = model.enter_training_phase
        sources = []

        def enter(name, source, optimizer, multiplier):
            original_enter(name, source, optimizer, multiplier)
            sources.append(source)
            if source is not None:
                saved = trainer.checkpoint.load(*source)
                for key, value in model.persist_net().state_dict().items():
                    torch.testing.assert_close(value, saved['net'][key])
                if name == 'stock':
                    self.assertEqual(model.optimizer.scheduler.last_epoch, 1)
                    self.assertTrue(model.optimizer.optimizer.state)
                else:
                    self.assertFalse(model.optimizer.optimizer.state)
                    self.assertEqual(model.optimizer.scheduler.last_epoch, 0)

        with patch.object(trainer.metrics, 'collect_fit_epoch', controlled_validation), \
                patch.object(model, 'enter_training_phase', enter):
            model.fit()
        self.assertEqual(sources, [None, (0, 0), (3, 1)])
        self.assertEqual(trainer.status.epoch, 4)
        assert controller.state is not None
        self.assertEqual(controller.state.index, 2)
        self.assertEqual(trainer.status[3].events[0].type, FittingEventType.NEW_PHASE)
        self.assertEqual(trainer.status[3].events[0].reason, 'Phase converged')
        self.assertEqual(trainer.status[4].details['source_checkpoint'], (0, 0))
        self.assertEqual(trainer.status[4].epoch, 3)

    def test_quality_retry_restarts_from_first_phase_and_scales_learning_rate(self):
        trainer = self.trainer(phases=[
            {'name': 'common', 'max_epochs': 2, 'lr_multiplier': .5},
            {'name': 'joint', 'max_epochs': 2, 'min_epochs': 1, 'lr_multiplier': .2},
        ], retry=True)
        retry = next(cb for cb in trainer.callback.callbacks if isinstance(cb, BadAttemptRetrain))
        retry.on_fit_model_start()
        retry.early_exit = retry.moderate_early_exit = 0
        retry.min_ic = -2.
        retry.max_attempt = 1
        trainer._deposition = Mock()
        old_net = trainer.model.persist_net()
        rates = []
        start = trainer.on_new_phase

        def observe():
            start()
            rates.append(trainer.model.optimizer.optimizer.param_groups[0]['lr_param'])
            self.assertIs(trainer.metrics.loss_function.net, trainer.model.persist_net())
            if trainer.status.phase == 1:
                self.enterContext(patch.object(trainer.model.persist_net(), 'phase_ready', return_value=True))

        with patch.object(trainer, 'on_new_phase', observe):
            trainer.model.fit()
        self.assertIsNot(trainer.model.persist_net(), old_net)
        self.assertEqual(trainer.status.attempt, 1)
        self.assertEqual(trainer.status.epoch, 2)
        np.testing.assert_allclose(rates, np.array([.5, .2, .15, .06]) * .005)
        self.assertEqual([row.phase for row in trainer.status.fitting_epochs.epochs[1:]], [0, 0, 1, 0, 0, 1])

    def test_short_phase_budget_does_not_force_an_early_exit_retry(self):
        trainer = self.trainer(phases=[
            {'name': 'common', 'max_epochs': 1}, {'name': 'joint', 'max_epochs': 1},
        ], retry=True)
        retry = next(cb for cb in trainer.callback.callbacks if isinstance(cb, BadAttemptRetrain))
        retry.on_fit_model_start()
        retry.min_ic = -2.
        retry.max_attempt = 1
        trainer.model.fit()
        self.assertEqual(trainer.status.attempt, 0)
        self.assertEqual(trainer.status.epoch, 1)
        self.assertFalse(retry.is_early_exit)
        retry.min_ic = 2.
        self.assertTrue(retry.is_low_ic)

    def test_nan_redo_preempts_pending_phase_change(self):
        trainer = self.trainer(phases=[
            {'name': 'common', 'max_epochs': 1}, {'name': 'joint', 'max_epochs': 1},
        ], retry=True)
        retry = next(cb for cb in trainer.callback.callbacks if isinstance(cb, BadAttemptRetrain))
        retry.on_fit_model_start()
        retry.max_attempt = 0
        before = trainer.on_fit_epoch_end_before

        def inject_late_nan():
            if trainer.status.redo == 0:
                self.assertEqual(trainer.status.current.continue_status, 'new_phase')
                # Simulate the retry handler detecting a bad step after validation.
                retry.is_nanloss = True
                trainer.metrics.epoch_train_metrics.tables['totals'][0].iloc[0, 0] = float('nan')
                next(trainer.model.persist_net().parameters()).data.fill_(float('nan'))
                self.finish_writes(trainer)
            before()

        with patch.object(trainer, 'on_fit_epoch_end_before', inject_late_nan):
            trainer.model.fit()
        self.assertEqual(trainer.status.redo, 1)
        self.assertEqual([row.phase for row in trainer.status.fitting_epochs.epochs[1:]], [0, 0, 1])
        self.assertIsNone(trainer.status[2].details['source_checkpoint'])
        self.assertEqual(trainer.metrics.model_metrics.attempt_metric_results, [None])
        self.assertFalse(trainer.model.param_has_nan)

    def test_model_rule_respects_minimum_and_budget_and_repeated_names(self):
        trainer = self.trainer(phases=[
            {'name': 'joint', 'min_epochs': 2, 'max_epochs': 4, 'patience': None},
            {'name': 'joint', 'min_epochs': 1, 'max_epochs': 2, 'patience': None},
        ])
        contexts = []

        def custom_rule(context):
            contexts.append(context)
            return len(contexts) == 1

        with patch.object(trainer.model.persist_net(), 'phase_ready', custom_rule):
            trainer.model.fit()
        self.assertEqual([len(c.history) for c in contexts], [2, 1])
        self.assertTrue(all(not c.default_ready for c in contexts))
        self.assertEqual([row.phase for row in trainer.status.fitting_epochs.epochs[1:]], [0, 0, 1, 1])

    def test_model_rejects_invalid_plans_before_first_batch(self):
        for names, error in [
            (['stock', 'joint'], 'requires a previous'),
            (['common', 'stock'], 'cannot be the final'),
            (['unknown'], 'does not support'),
        ]:
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, error):
                self.trainer(phases=[{'name': name, 'max_epochs': 1} for name in names])
