"""Check the effective budget and data contract of the three daily ASTGNN experiments."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.proj import PATH
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.res.model.lifecycle.manager import ModelLifecycle
from src.ops.scheduling import worklists

__all__ = []


class AstgnnBaseSchedulesTest(unittest.TestCase):
    def test_three_independent_fits_share_budget_and_universe(self):
        merged, _, errors = worklists.load()
        self.assertFalse(errors)
        sources = [source for source in merged['_sources'].values()
                   if source['path'].endswith('/astgnn_day_base_abc.yaml')]
        self.assertEqual([s['reference'] for s in sources],
                         [f'astgnn/astgnn_day_base_{letter}' for letter in 'abc'])
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, subdir in [('model', 'models'), ('model_nn', 'models/nn'), ('lc_machine', 'local')]:
            self.enterContext(patch.object(PATH, key, root / subdir))
        self.enterContext(patch.object(ModelPath, 'log_operation'))
        settings = []
        builds = set()
        for source, variant in zip(sources, ('single', 'auxiliary', 'decomposed'), strict=True):
            opts = source['options']
            self.assertEqual(opts['lifecycle'], {'mode': 'sparse', 'step': 2})
            self.assertEqual((opts['stage'], opts['short_test'], opts['resume'], opts['force']),
                             (0, False, False, False))
            self.assertNotIn('after', opts)
            cfg = start_model(ModelConfig(schedule_name=source['reference'], stage=opts['stage'], resume=0,
                                          selection=0, short_test=False, lifecycle_options=opts['lifecycle'], vb_level='never'))
            self.assertTrue(cfg.base_path.base.is_relative_to(root))
            self.assertEqual(cfg.queue_of_stages, ['data', 'fit', 'test'])
            self.assertEqual(ModelLifecycle.selected_nodes(cfg, [20170103, 20170630, 20171226]),
                             [20170103, 20171226])
            builds.add(str(cfg.base_path))
            self.assertEqual(cfg.model_module, 'astgnn_base')
            self.assertEqual(cfg.labels, ['y_raw5@rtn_lag1_5'])
            self.assertEqual(cfg.label_normalization, 'standardize_first')
            self.assertEqual(cfg.seq_lens, {'day': 30, 'indus': 1, 'style': 30})
            self.assertEqual(cfg.seq_steps, {'day': 1, 'indus': 1, 'style': 1})
            self.assertEqual(cfg.sample_method, 'sequential')
            self.assertEqual((cfg.random_seed, cfg.special['paired_fit_seed'], cfg.transfer_training),
                             (42, True, False))
            self.assertEqual((cfg.window, cfg.max_epoch, cfg.weight_scheme('fit')), (2400, 200, 'equal'))
            self.assertEqual(cfg.submodels, ['best'])
            params, = cfg.algo_config.params
            self.assertEqual(params['variant'], variant)
            self.assertEqual(cfg.training_phases, [] if variant == 'single' else [
                {'name': 'common', 'max_epochs': 40},
                {'name': 'stock', 'max_epochs': 60},
                {'name': 'joint', 'max_epochs': 100, 'lr_multiplier': .2},
            ])
            settings.append(({key: value for key, value in cfg.model_config.Param.flattened.items()
                              if key != 'train.phases' and key.startswith(('train.', 'callbacks.', 'env.', 'input.'))},
                             {key: value for key, value in params.items() if key != 'variant'}))
        self.assertEqual(len(builds), 3)
        self.assertEqual(settings[0], settings[1])
        self.assertEqual(settings[1], settings[2])

    def test_cross_date_batches_or_overlapping_returns_rejected(self):
        for override, message in [
            ({'train.dataloader.sample_method': 'train_shuffle'}, 'sequential'),
            ({'train.dataloader.purge_horizon': 5}, 'forward return'),
            ({'train.skip_horizon': 6}, 'forward return'),
        ]:
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, message):
                ModelConfig(schedule_name='astgnn/astgnn_day_base_b', stage=0, resume=0,
                            selection=0, short_test=False, override=override, vb_level='never')
