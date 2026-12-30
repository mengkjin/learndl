"""Check the paired z5 worklist and independent evaluation of final and best weights."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from src.proj import PATH, Proj
from src.res.algo import AlgoModule
from src.res.model.callback import ConsolidateCallBack
from src.res.model.callback.fit import BadAttemptRetrain
from src.res.model.callback.specific.astgnn import AstgnnStandardizedReturnDiagnostics
from src.res.model.callback.test.basic import BasicTestResult
from src.res.model.callback.test.detail import DetailedAlphaAnalysis
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.res.model.lifecycle.model_source import parse_model_source
from src.ops.scheduling import worklists
from src.ops.scheduling.worklist_state import WorklistState

__all__ = []


class AstgnnP0Test(unittest.TestCase):
    def test_idle_admission_requires_v080_and_financial_replay(self):
        worklist, _, errors = worklists.load()
        self.assertFalse(errors)
        for mode in ('no_graph', 'learned', 'uniform'):
            name = f'astgnn_day_p0_z5_{mode}'
            options = worklist['_sources'][name]['options']
            self.assertEqual(options['after_maintenance'], 'financial_history_replay')
            with self.subTest(name=name), patch('src.ops.maintenance_work.continuous_wait_reason') as maintenance:
                with patch.object(Proj, 'version', '0.7.34'):
                    self.assertEqual(WorklistState.wait_reason(worklist, name, options),
                                     'Waiting for code version >= 0.8.0 (current 0.7.34)')
                    maintenance.assert_not_called()
                with patch.object(Proj, 'version', '0.8.0'):
                    maintenance.return_value = 'Waiting for financial_history_replay: pending'
                    self.assertEqual(WorklistState.wait_reason(worklist, name, options), maintenance.return_value)
                    maintenance.assert_called_once_with('financial_history_replay')
                    maintenance.return_value = None
                    self.assertIsNone(WorklistState.wait_reason(worklist, name, options))

    def test_paired_schedules_and_initial_predictions(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for key, subdir in [('model', 'models'), ('model_nn', 'models/nn'), ('lc_machine', 'local')]:
            self.enterContext(patch.object(PATH, key, root / subdir))
        self.enterContext(patch.object(ModelPath, 'log_operation'))
        merged, _, errors = worklists.load()
        self.assertFalse(errors)
        sources = [s for s in merged['_sources'].values() if s['path'].endswith('/astgnn_day_p0_z5.yaml')]
        modes = ['no_graph', 'learned', 'uniform']
        self.assertEqual([s['reference'] for s in sources], [f'astgnn/astgnn_day_p0_z5_{m}' for m in modes])
        settings = []
        outputs = []
        builds = set()
        inputs = [torch.randn(32, 30, dim) for dim in (6, 10)]
        for source, mode in zip(sources, modes, strict=True):
            opts = source['options']
            self.assertEqual(opts['lifecycle'], {'mode': 'sparse', 'step': 2})
            self.assertEqual((opts['stage'], opts['resume'], opts['force'], opts['short_test']), (0, False, False, False))
            self.assertNotIn('after', opts)
            cfg = start_model(ModelConfig(schedule_name=source['reference'], stage=0, resume=0, selection=0,
                                          short_test=False, lifecycle_options=opts['lifecycle'], vb_level='never'))
            self.assertTrue(cfg.base_path.base.is_relative_to(root))
            builds.add(cfg.base_path.base)
            self.assertEqual(cfg.queue_of_stages, ['data', 'fit', 'test'])
            self.assertEqual(cfg.submodels, ['best', 'last'])
            self.assertEqual(cfg.model_module, 'astgnn')
            self.assertEqual(cfg.labels, ['y_raw5@rtn_lag1_5', 'rtn_lag1_20'])
            self.assertEqual(cfg.seq_lens, {'day': 30, 'style': 30})
            self.assertEqual(cfg.label_normalization, 'standardize_first')
            self.assertEqual((cfg.window, cfg.max_epoch, cfg.fitting_step, cfg.random_seed), (2400, 80, 5, 42))
            self.assertTrue(cfg.special['paired_fit_seed'])
            self.assertFalse(cfg.training_phases or cfg.transfer_training)
            callbacks = ConsolidateCallBack(cfg).callbacks
            names = {type(cb).__name__ for cb in callbacks}
            self.assertTrue({'FullEpochBudget', 'BasicTestResult', 'DetailedAlphaAnalysis',
                             'AstgnnStandardizedReturnDiagnostics'} <= names)
            self.assertNotIn('EarlyStoppage', names)
            retry = next(cb for cb in callbacks if isinstance(cb, BadAttemptRetrain))
            self.assertEqual((retry.max_attempt, retry.max_nan_redo), (0, 0))
            params, = cfg.model_param
            self.assertEqual(params['variant'], 'no_graph' if mode == 'no_graph' else 'gated_graph')
            self.assertEqual(params['graph_aggregation'], 'uniform' if mode == 'uniform' else 'learned')
            self.assertEqual(params['loss_graph_gate_lamb'], 0.)
            settings.append(({k: v for k, v in cfg.model_config.Param.flattened.items()
                              if k.startswith(('train.', 'callbacks.', 'env.', 'input.'))},
                             {k: v for k, v in params.items() if k not in ('variant', 'graph_aggregation')}))
            torch.manual_seed(42)
            model = AlgoModule.get_nn('astgnn', dict(params, input_dim=[6, 10])).train()
            outputs.append(model(inputs))
        self.assertEqual(len(builds), 3)
        for index in (1, 2):
            self.assertEqual(settings[index], settings[0])
            torch.testing.assert_close(outputs[index], outputs[0], atol=0, rtol=0)

    def test_both_scores_reach_diagnostics_portfolios_and_resume_checks(self):
        date = 20260105
        y = np.arange(64, dtype=float)
        frame = pd.concat([pd.DataFrame(dict(model_num=0, model_date=20251126, date=date, secid=y,
                                             submodel=name, pred=sign*y, label=y, rtn_lag1_10=y))
                           for name, sign in [('best', 1), ('last', -1)]], ignore_index=True)
        scores = AstgnnStandardizedReturnDiagnostics.daily_scores(frame)
        np.testing.assert_allclose(scores.rankic_5d, [1., -1.])
        np.testing.assert_allclose(scores.rankic_10d, [1., -1.])
        detail = Mock(spec=DetailedAlphaAnalysis, repair_dates=None, factor_names=['best', 'last'])
        detail.record.get_avg_preds.return_value = frame
        factor = DetailedAlphaAnalysis.get_factor(detail, np.array([date]))
        self.assertEqual(list(factor.factor_names), ['best', 'last'])
        self.assertEqual(len(factor.alpha_models()), 2)
        for name in ('best', 'last'):
            self.assertEqual(parse_model_source(f'astgnn@astgnn_day_p0_z5_uniform@1@0@{name}')[-1], name)
        scores[list(BasicTestResult._stat_cols)] = 0.
        self.assertEqual(len(BasicTestResult.complete_dates(scores.iloc[:1], [0], ['best', 'last'])), 0)
        np.testing.assert_array_equal(BasicTestResult.complete_dates(scores, [0], ['best', 'last']), [date])
