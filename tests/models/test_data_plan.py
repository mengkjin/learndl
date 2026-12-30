"""Exercise the model input plans independently of any training or archive writes."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.res.model.config.config import ModelConfig
from src.res.model.data.data_module import DataModule
from src.res.model.lifecycle.data_plan import date_plan, evaluation_window, explicit_split, fit_window
from src.res.model.lifecycle import hidden_plan
from src.res.model.lifecycle.state import LifecycleState


class DataPlanTest(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([20240102, 20240103, 20240104, 20240105, 20240108])
        self.config = Mock(spec=ModelConfig, requires_fit=True, Param={}, skip_horizon=0,
                           labels=['std_lag0_1'], queue_of_stages=['fit', 'test'])

    def plan(self, predict=False):
        return date_plan(self.config, self.axis, begin=20240103, end=20240105, predict=predict, logger=Mock())

    def test_resume_nodes_see_full_axis_and_only_later_dates_are_tested(self):
        loader = SimpleNamespace(config=self.config, resume_input=(None, self.axis, []),
                                 datas=SimpleNamespace(date=self.axis[-1:]), use_data='fit',
                                 beg_date=20240103, end_date=20240105, logger=Mock())
        with patch.object(LifecycleState, 'training_nodes', return_value=[20240104]) as nodes:
            DataModule.set_critical_dates(cast(DataModule, loader))
            nodes.assert_called_once_with(self.config, self.axis)
            np.testing.assert_array_equal(loader.data_dates, [20240103, 20240104, 20240105])
            np.testing.assert_array_equal(loader.model_date_list, [20240104])
            np.testing.assert_array_equal(loader.test_full_dates, [20240105])
            self.assertEqual(self.config.queue_of_stages, ['fit', 'test'])
            nodes.return_value = [20240105]
            self.assertTrue(self.plan().skip_test)
            self.assertEqual(self.config.queue_of_stages, ['fit', 'test'])
            DataModule.set_critical_dates(cast(DataModule, loader))
            self.assertEqual(self.config.queue_of_stages, ['fit'])
            nodes.return_value = []
            with self.assertRaisesRegex(ValueError, 'No model dates'):
                self.plan()

    def test_monthly_and_predict_axes_bypass_rolling_nodes(self):
        with patch.object(LifecycleState, 'training_nodes', side_effect=AssertionError):
            self.config.requires_fit = False
            monthly = self.plan()
            np.testing.assert_array_equal(monthly.test_dates, self.axis[1:-1])
            np.testing.assert_array_equal(monthly.model_dates, [20231229] * 3)
            self.config.requires_fit = True
            self.config.Param['train.factor_sequence.folds'] = [{'model_date': 20240104}]
            predict = self.plan(predict=True)
            np.testing.assert_array_equal(predict.model_dates, [20240103])
            np.testing.assert_array_equal(predict.test_dates, [20240104, 20240105])

    def test_resumed_evaluation_keeps_label_context_separate_from_test_dates(self):
        window = evaluation_window(self.axis, self.axis[2:], start=20240104, end=20240105,
                                   feature_length=2, label_length=2, resume_date=20240108)
        self.assertEqual((window.begin, window.end), (1, 4))
        np.testing.assert_array_equal(window.early_dates, [20240104])
        np.testing.assert_array_equal(window.test_dates, [20240105])
        empty = evaluation_window(self.axis, self.axis[:0], start=20240104, end=20240105,
                                  feature_length=2, label_length=1)
        self.assertEqual((empty.begin, empty.end), (3, 4))
        self.assertFalse(len(empty.test_dates))

    def test_frozen_fold_calendar_and_split_use_the_same_node(self):
        self.config.Param['train.factor_sequence.folds'] = [
            {'model_date': 20240103, 'train': [20231228], 'valid': [20240102], 'test': [20240104, 20240105]}]
        with patch.object(LifecycleState, 'selected_nodes', return_value=[20240103]):
            plan = self.plan()
            np.testing.assert_array_equal(plan.model_dates, [20240103])
            np.testing.assert_array_equal(plan.test_dates, [20240104, 20240105])
        with patch.object(LifecycleState, 'compressed_split', side_effect=lambda _, split, available: split):
            self.assertEqual(explicit_split(self.config, 20240103, {20231228, 20240102}),
                             {'train': {20231228}, 'valid': {20240102}})
            with self.assertRaisesRegex(ValueError, 'Explicit valid'):
                explicit_split(self.config, 20240103, {20231228})
            with self.assertRaisesRegex(ValueError, 'one frozen split'):
                explicit_split(self.config, 20240104, set())

    def test_label_horizon_purges_both_boundaries_after_budget_selection(self):
        self.config.Param.update({'train.factor_sequence.train_dates': [20240102],
                                  'train.factor_sequence.valid_dates': [20240104]})
        available = set(self.axis.tolist())
        with patch.object(LifecycleState, 'compressed_split', side_effect=lambda _, split, dates: split):
            self.assertEqual(explicit_split(self.config, 20240105, available),
                             {'train': {20240102}, 'valid': {20240104}})
            with self.assertRaisesRegex(ValueError, 'test boundary'):
                explicit_split(self.config, 20240104, available)
            self.config.labels = ['std_lag1_1']
            with self.assertRaisesRegex(ValueError, 'validation boundary'):
                explicit_split(self.config, 20240108, available)

    def test_non_frozen_fit_requires_exact_mature_finite_cutoff(self):
        labels = torch.zeros(2, len(self.axis), 1, 2)
        loader = SimpleNamespace(config=self.config, input_keys=['day'],
                                 datas=SimpleNamespace(date=self.axis, y=SimpleNamespace(values=labels)))
        self.assertEqual(DataModule.fit_history_end(cast(DataModule, loader), 20240105), 3)
        labels[:, 2, :, 1] = torch.nan
        with self.assertRaisesRegex(ValueError, 'Missing fit labels on 20240104'):
            DataModule.fit_history_end(cast(DataModule, loader), 20240105)
        self.config.labels = ['std_lag1_1']
        with self.assertRaisesRegex(ValueError, 'crosses model date'):
            fit_window(self.config, self.axis, 20240105, factor_sequence=False)
        with self.assertRaisesRegex(ValueError, 'Missing fit history'):
            fit_window(self.config, self.axis[:2], 20240105, factor_sequence=True)
        self.config.Param['train.factor_sequence.train_dates'] = [20240102]
        frozen = fit_window(self.config, self.axis[:2], 20240105, factor_sequence=True)
        self.assertTrue(frozen.frozen)
        self.assertEqual(frozen.end, 2)

    def test_sources_stay_locked_through_selection_and_unlock_after_failure(self):
        sources = [Mock(), Mock()]
        config = Mock(spec=ModelConfig, value_dict={'hidden_sources': sources}, base_path=Mock())
        events = []

        @contextmanager
        def hold(*args, **kwargs):
            events.append('lock')
            try:
                yield
            finally:
                events.append('release')

        with (patch.object(hidden_plan, 'hold_hidden_sources', side_effect=hold),
              patch.object(hidden_plan, 'resolve_hidden_sources') as resolve,
              patch.object(hidden_plan, 'checkpoint', return_value=20240102) as checkpoint):
            with self.assertRaisesRegex(ValueError, 'locked source'):
                with hidden_plan.locked_hidden_inputs(config, ['a', 'b'], phase='data') as inputs:
                    self.assertEqual(events, ['lock'])
                    predictor = Mock(bound_hidden_source=sources[1])
                    self.assertEqual(inputs[1].select(predictor, 20240105, phase='fit'), 20240102)
                    checkpoint.assert_called_once_with(config.base_path, sources[1], 20240105, phase='fit', index=2)
                    inputs[0].select(predictor, 20240105, phase='fit')
            resolve.assert_not_called()
            self.assertEqual(events, ['lock', 'release'])
            config.value_dict.clear()
            config.input_hidden_types = ['one', 'two']
            resolve.return_value = sources
            with self.assertRaises(ValueError):
                with hidden_plan.locked_hidden_inputs(config, ['a'], phase='test'):
                    self.fail('Mismatched keys')
            resolve.assert_called_once_with(config.base_path, ['one', 'two'], phase='test')
            self.assertEqual(events, ['lock', 'release', 'lock', 'release'])
