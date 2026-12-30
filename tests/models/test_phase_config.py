"""Effective schedule, lifecycle and callback registration checks for staged neural training."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.proj import PATH
from src.res.model.callback import ConsolidateCallBack
from src.res.model.callback.fit import BadAttemptRetrain, EarlyStoppage, PhaseController
from src.res.model.callback.specific.global2top import SpecificCB_Global2Top
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath

__all__ = []


class PhaseConfigTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, folder in [('model', 'models'), ('model_nn', 'models/nn'), ('model_st', 'models/st'),
                            ('lc_machine', 'local')]:
            self.enterContext(patch.object(PATH, key, root / folder))
        self.enterContext(patch.object(ModelPath, 'log_operation'))

    @staticmethod
    def config(name='astgnn/astgnn_day_base_b', *, short_test=False, override: dict | None = None):
        return ModelConfig(schedule_name=name, override=override, short_test=short_test, stage=1, resume=0,
                           selection=0, vb_level='never')

    @staticmethod
    def callbacks(config):
        return [type(cb) for cb in ConsolidateCallBack(config).callbacks]

    def test_automatic_registration_and_legacy_paths(self):
        ordinary = self.config('astgnn/astgnn_day_base_a')
        self.assertNotIn('train.phases', ordinary.Param)
        self.assertEqual(ordinary.training_phases, [])
        self.assertIn(EarlyStoppage, self.callbacks(ordinary))
        self.assertNotIn(PhaseController, self.callbacks(ordinary))
        for variant in ('b', 'c'):
            config = self.config(f'astgnn/astgnn_day_base_{variant}')
            active = self.callbacks(config)
            self.assertEqual(active.count(PhaseController), 1)
            self.assertNotIn(EarlyStoppage, active)
            self.assertIn(BadAttemptRetrain, active)
        for explicit in ([], ['PhaseController', 'EarlyStoppage']):
            config = self.config(override={'train.callbacks': explicit})
            self.assertEqual(self.callbacks(config), [PhaseController])
        legacy = self.config('gru/gru_day_new_best')
        self.assertIn(SpecificCB_Global2Top, self.callbacks(legacy))
        self.assertNotIn(PhaseController, self.callbacks(legacy))
        self.assertNotIn(EarlyStoppage, self.callbacks(legacy))

    def test_global2top_and_phase_controller_are_mutually_exclusive(self):
        for override in [
            {'model.special.global2top': True},
            {'model.name': 'experiment_global2top'},
            {'train.callbacks': ['SpecificCB_Global2Top']},
            {'train.criterion.loss': {'global2top': {}}},
            {'train.criterion.accuracy': {'global2top': {}}},
        ]:
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, 'Global2Top'):
                self.config(override=override)
        with self.assertRaisesRegex(ValueError, 'Global2Top'):
            ModelConfig(module='nn@gru_global2top', override={'train.phases': [{'name': 'fit', 'max_epochs': 2}]},
                        short_test=False, vb_level='never')
        config = self.config()
        config['model.special.global2top'] = True
        with self.assertRaisesRegex(ValueError, 'Global2Top'):
            ConsolidateCallBack(config)

    def test_invalid_phase_declarations(self):
        joint = {'name': 'joint', 'max_epochs': 10}
        options = [
            [], 'joint', joint, ['joint'], [{}], [{'name': 'joint'}],
            [joint | {'unknown': False}], [joint | {'max_epochs': True}], [joint | {'name': ' '}],
            [joint | {'min_epochs': 11}], [joint | {'max_epochs': 0}], [joint | {'patience': -1}],
            [joint | {'lr_multiplier': 0}], [joint | {'min_delta': float('nan')}],
            [joint | {'optimizer': 'keep'}], [joint | {'init_from': 'last'}],
            [joint, joint | {'init_from': 'invalid'}], [joint, joint | {'optimizer': 'invalid'}],
            [joint, joint | {'optimizer': 'keep', 'lr_multiplier': .5}], [joint, joint | {'max_epochs': 191}],
        ]
        for plan in options:
            with self.subTest(plan=plan), self.assertRaisesRegex(ValueError, 'train.phases'):
                self.config(override={'train.phases': plan})
        for override in [
            {'train.phases': None, 'train.callbacks': ['PhaseController']},
            {'train.callbacks': ['PhaseController'] * 2},
            {'train.max_epoch': 200.5},
            {'model.module.nn.boost_head': True},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.config(override=override)
        with self.assertRaisesRegex(ValueError, 'neural network'):
            ModelConfig(module='lgbm', override={'train.phases': [joint]}, short_test=False, vb_level='never')
        with self.assertRaisesRegex(ValueError, 'exceeds train.max_epoch'):
            self.config(short_test=True, override={'train.phases': [joint | {'max_epochs': 201}]})

    def test_quick_and_short_budgets_keep_all_phases_without_changing_target(self):
        short = start_model(self.config(short_test=True))
        self.assertEqual(short.max_epoch, 3)
        self.assertEqual([p['max_epochs'] for p in short.training_phases], [1, 1, 1])
        quick = start_model(self.config())
        self.assertEqual(quick.max_epoch, 20)
        self.assertEqual([p['max_epochs'] for p in quick.training_phases], [4, 6, 10])
        target = PATH.read_yaml(quick.base_path.conf_file('model'))
        self.assertEqual([p['max_epochs'] for p in target['train.phases']], [40, 60, 100])
        for source in (short, quick):
            restored = start_model(ModelConfig(source.base_path, schedule_name=source.model_config.schedule_name,
                                               stage=2, resume=1, selection=0, vb_level='never'))
            self.assertEqual(restored.max_epoch, source.max_epoch)
            self.assertEqual(restored.training_phases, source.training_phases)

    def test_saved_plan_takes_precedence_on_resume_including_unstaged_models(self):
        adjusted = [
            {'name': 'common', 'max_epochs': 10, 'patience': None},
            {'name': 'joint', 'max_epochs': 9, 'optimizer': 'keep', 'init_from': 'last'},
        ]
        for variant, plan in [('b', None), ('c', adjusted)]:
            config = start_model(self.config(f'astgnn/astgnn_day_base_{variant}', override={'train.phases': plan}))
            self.assertEqual(config.training_phases, plan or [])
            restored = ModelConfig(config.base_path, schedule_name=config.model_config.schedule_name,
                                   stage=2, resume=1, selection=0, short_test=False, vb_level='never')
            self.assertEqual(restored.training_phases, plan or [])
            self.assertEqual(PhaseController in self.callbacks(restored), plan is not None)
