"""Regression cases for date limits, test coverage and automatic thresholds."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from src.automation.scheduling import model_update_work
from src.res.model.util import model_update


class ModelUpdateTest(TestCase):
    def test_worker_reopens_absolute_path_from_test_ticket(self):
        from src.proj import PATH
        from src.res.model.model_module.application.trainer import ModelTrainer
        from src.res.model.util.core import ModelPath

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with (patch.object(PATH, 'model', root), patch.object(PATH, 'model_nn', root / 'nn'),
                  patch.object(model_update, 'scan_model_updates', return_value=[
                      {'build': 'original', 'target': 20261204}]) as scan,
                  patch.object(ModelTrainer, 'GO') as go):
                model = ModelPath('nn@gru@test')
                model.base.mkdir(parents=True)
                model_update_work.resume({'model_path': str(model.base), 'end': 20261204,
                                          'model_build': 'original'})
                scan.assert_called_once_with([model.full_name], automatic=True)
                self.assertEqual(go.call_args.kwargs['base_path'].base, model.base)
                self.assertFalse(go.call_args.kwargs['test_plot'])

    def test_non_production_alignment_never_enables_plots(self):
        from src.automation.scheduling import training_scheduler
        from src.res.model.model_module.application.trainer import ModelTrainer

        plan = model_update.ModelUpdate(model='nn@gru@test', build='build', production=False, target=20261204,
                                       limiting_dates={}, ready_through=20261204, missing_nodes=[],
                                       missing_tests=[20261204], pending_metrics=[], gap_sessions=1, reason='due')
        model = Mock(base=Path('test'), full_name=plan['model'], is_short_test=False)
        with (patch.object(model_update, 'ModelPath', return_value=model),
              patch.object(model_update.ModelLifecycle, 'lock', return_value=nullcontext()),
              patch.object(model_update, 'scan_model_updates', return_value=[plan]),
              patch.object(training_scheduler, 'admit', return_value=nullcontext()),
              patch.object(ModelTrainer, 'GO') as go):
            self.assertEqual(model_update.advance_model_update(plan, test_plot=True)['status'], 'success')
        self.assertIs(go.call_args.kwargs['test_plot'], False)
        self.assertEqual(go.call_args.kwargs['stage'], 2)

    def test_prediction_bounds_cannot_hide_missing_member_dates(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            folder = base / 'snapshot/pred_recorder/preds'
            folder.mkdir(parents=True)
            pd.DataFrame({'date': [20261111, 20261111, 20261112],
                          'submodel': ['best', 'swa', 'best']}).to_feather(
                folder / '0.20261110.20261111.20261112.feather')
            covered = model_update._test_coverage(base, ['best', 'swa'], [0], {})
        self.assertEqual(covered, {(0, 20261110): {20261111}})

    def test_saved_ceiling_explicit_target_and_production_exemption(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            model = Mock(base=base, full_name='nn@gru@test', is_short_test=False)
            config = Mock()
            config.model_config.end_date = 20261112
            config.beg_date = 20270104
            with (patch.object(model_update, 'ModelConfig', return_value=config),
                  patch.object(model_update.CALENDAR, 'td', side_effect=lambda value: value),
                  patch.object(model_update, 'ModelLifecycle', return_value=SimpleNamespace(state={}))):
                automatic = model_update._scan(model, None, 20270106, 20270106, 20261231, None)
                aligned = model_update._scan(model, 20270106, 20270106, 20270106, 20261231, None)
                production = model_update._scan(model, 20270102, 20270106, 20270106, 20261231, {})
        self.assertEqual(automatic['target'], 20261112)
        self.assertEqual(aligned['target'], 20261231)
        self.assertEqual(production['target'], 20270102)
        self.assertTrue(production['production'])

    def test_automatic_threshold_and_worker_mode(self):
        def plan(name: str, gap: int, reason='due'):
            return {'model': name, 'build': name, 'target': 20261204, 'missing_nodes': [],
                    'missing_tests': list(range(gap)), 'pending_metrics': [], 'gap_sessions': gap,
                    'reason': reason}

        plans = [plan('five', 5), plan('six', 6), plan('unready', 8, 'waiting for model inputs')]
        installed = {'watchdog': {'jobs': {model_update_work.TASK: {'enabled': True}}}}
        with (patch.object(model_update_work, 'installed_config', return_value=installed),
              patch.object(model_update, 'scan_model_updates', return_value=plans) as scan):
            store = Mock()
            store.owned.return_value = []
            self.assertIsNone(model_update_work.candidate(store, 'legacy'))
            scan.assert_not_called()
            self.assertIsNone(model_update_work.candidate(store, 'unified', selected='five'))
            result = model_update_work.candidate(store, 'unified')
            assert result is not None
            self.assertEqual(result['task'], 'six')
            self.assertEqual(result['training_priority'], 'non_production')
