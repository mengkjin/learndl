"""Regression cases for date limits, test coverage and automatic thresholds."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import pandas as pd

from src.ops.scheduling import model_update_work
from src.res.model.workflow import model_update
from src.res.model.lifecycle.model_properties import Phase, has_completed_fit
from src.shared.model_provenance import write_properties
from src.shared.model_provenance import metadata_path, read_properties

__all__ = ['ModelUpdateTest']


class ModelUpdateTest(TestCase):
    def setUp(self):
        from src.proj import PATH

        # Admission reads and refreshes the dependency snapshot for the test models.
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(PATH, 'runtime', root))

    def test_failed_fit_requires_formal_recovery_across_the_original_grid(self):
        from src.proj import PATH

        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(PATH, 'model_nn', root))
        model = model_update.ModelPath('nn@gru@sample')
        weight = model.base / 'archive/0/20250102/best/state_dict.pt'
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b'partial')
        trainer = SimpleNamespace(base_path=model, config=SimpleNamespace(is_resuming=False, model_num_list=[0, 1]),
                                  data=SimpleNamespace(model_date_list=[20250102, 20250203]))

        def fit(run_id, operation, status='success', *, worked=True, options=None):
            trainer.training_run = SimpleNamespace(run_id=run_id, data={'git': {'head': 'head'}, 'requested': options or {}})
            trainer.run_operation = operation
            phase = Phase(trainer, 'initial_training')
            if worked:
                phase.worked(20240102, 20241231)
            phase.finish(status)
            return read_properties(phase.path)

        self.assertFalse(model_update.automatic_model_eligible(model))
        fit('first', 'schedule', 'failed')
        trainer.config.is_resuming = True
        fit('incremental', 'model_update')
        self.assertFalse(model_update.automatic_model_eligible(model))
        with (patch.object(model_update.ModelLifecycle, 'registrations', return_value=[]),
              patch.object(model_update, '_scan', side_effect=AssertionError('premature update scan'))):
            pending, = model_update.scan_model_updates([model.full_name], automatic=True)
            self.assertEqual(pending['reason'], 'no completed training')
            self.assertEqual(pending['gap_sessions'], 0)
        trainer.data.model_date_list = [20250203]
        fit('partial', 'resume_train')
        self.assertFalse(model_update.automatic_model_eligible(model))
        trainer.data.model_date_list = [20250102, 20250203]
        trainer.config.model_num_list = [0]
        fit('member', 'schedule')
        self.assertFalse(model_update.automatic_model_eligible(model))
        trainer.config.model_num_list = [0, 1]
        fit('recovered', 'schedule', worked=False)
        self.assertTrue(model_update.automatic_model_eligible(model))
        fit('later', 'model_update', 'failed')
        initial = fit('update', 'model_update')['initial_training']
        self.assertEqual(initial['status'], 'failed')
        self.assertEqual(initial['completed_by'], 'recovered')
        self.assertTrue(model_update.automatic_model_eligible(model))
        write_properties(metadata_path(model.base, 'property.jsonl'), {})
        fit('update-only', 'model_update', worked=False)
        fit('subset', 'resume_train', worked=False, options={'end': 20250203})
        self.assertFalse(model_update.automatic_model_eligible(model))
        fit('verified', 'resume_train', worked=False)
        self.assertTrue(model_update.automatic_model_eligible(model))
        for operation in ('model_update', 'resume_train'):
            write_properties(metadata_path(model.base, 'property.jsonl'), {})
            fit('first-recorded', operation, options={'end': 20250203})
            self.assertFalse(model_update.automatic_model_eligible(model))
            fit('restricted', 'resume_train', options={'training_mode': 'sparse'})
            self.assertFalse(model_update.automatic_model_eligible(model))
            fit('shortened', 'resume_train', options={'model.end_date': 20250203})
            self.assertFalse(model_update.automatic_model_eligible(model))
            fit('formal', 'resume_train')
            self.assertTrue(model_update.automatic_model_eligible(model))
        for operation, paused in [('schedule', True), ('hidden_source_replacement', False)]:
            write_properties(metadata_path(model.base, 'property.jsonl'), {})
            trainer.config.is_resuming = paused
            with patch('src.ops.scheduling.training_maintenance.allows_empty_fit_resume', return_value=paused):
                fresh = fit('fresh', operation, options={'lifecycle_options': {'step': 2}})
            self.assertEqual(fresh['initial_training']['fit_dates'], trainer.data.model_date_list)
            self.assertTrue(model_update.automatic_model_eligible(model))

    def test_legacy_recovery_checks_training_source_and_survives_next_update(self):
        from src.proj import PATH

        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        run_id = 'a' * 32
        first_id = 'b' * 32
        records = {'initial_training': {'kind': 'initial_training', 'status': 'failed', 'run_id': first_id},
                   'resume_training': {'kind': 'resume_training', 'status': 'success', 'run_id': run_id}}
        self.assertFalse(has_completed_fit({'initial_training': {'status': 'estimated'}}))
        self.assertFalse(has_completed_fit({'initial_training': {'status': 'success', 'resume': True}}))
        self.assertFalse(has_completed_fit({'initial_training': {'status': 'success'}}))
        self.assertTrue(has_completed_fit({'initial_training': {'status': 'success', 'resume': False}}))
        self.assertTrue(has_completed_fit({'initial_training': {'status': 'failed',
                                                               'latest_full_training': {'status': 'success'}}}))
        with patch.object(PATH, 'lc_machine', base):
            path = base / 'training_history' / run_id / 'run.json'
            config = {'model.end_date': 20261214}
            PATH.dump_json(dict(run_id=first_id, model_config=config, algo_config={}, requested={'schedule_name': 'sample'}),
                           base / 'training_history' / first_id / 'run.json')
            history = dict(run_id=run_id, status='success', resume=True, stages=['fit', 'test'],
                           model_config=config, algo_config={})
            self.assertFalse(has_completed_fit(records))
            PATH.dump_json(dict(history, requested={'preserve_saved_config': True}), path)
            self.assertFalse(has_completed_fit(records))
            self.assertFalse(has_completed_fit({'initial_training': records['resume_training']}))
            PATH.dump_json(dict(history, requested={'schedule_name': 'sample'}, algo_config={'n_model': 1}),
                           path, overwrite=True)
            self.assertFalse(has_completed_fit(records))
            for partial in ({'lifecycle_options': {'step': 4}}, {'override': {'model.end_date': 20241231}},
                            {'training_mode': 'sparse'}):
                PATH.dump_json(dict(history, requested={'schedule_name': 'sample', **partial}), path, overwrite=True)
                self.assertFalse(has_completed_fit(records))
            PATH.dump_json(dict(history, requested={'schedule_name': 'sample'}), path, overwrite=True)
            self.assertTrue(has_completed_fit(records))
            original_path = base / 'training_history' / first_id / 'run.json'
            original = PATH.read_json(original_path)
            PATH.dump_json(dict(original, resume=True), original_path, overwrite=True)
            self.assertFalse(has_completed_fit(records))
            PATH.dump_json(original, original_path, overwrite=True)
            write_properties(metadata_path(base, 'property.jsonl'), records)
            trainer = SimpleNamespace(base_path=SimpleNamespace(base=base), run_operation='model_update',
                                      training_run=SimpleNamespace(run_id='update', data={'git': {'head': 'head'}}),
                                      config=SimpleNamespace(is_resuming=True))
            phase = Phase(trainer, 'initial_training')
            phase.worked(20250101, 20250131)
            phase.finish('success')
            self.assertEqual(read_properties(phase.path)['initial_training']['completed_by'], run_id)
            original_path.write_text('{')
            write_properties(phase.path, {'initial_training': records['initial_training']})
            trainer.run_operation = 'resume_train'
            trainer.training_run.run_id = 'verified'
            trainer.config.model_num_list = [0]
            trainer.data = SimpleNamespace(model_date_list=[20250102])
            Phase(trainer, 'initial_training').finish('success')
            self.assertEqual(read_properties(phase.path)['initial_training']['completed_by'], 'verified')

    def test_incomplete_date_blocks_fit_but_untrained_date_is_due(self):
        from src.ops.scheduling.run_store import RunStore
        from src.proj import Load

        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        dates = [20191217, 20201214, 20211210]
        sessions = [dates[0], 20201203, 20201204, 20201207, 20201208, 20201209, 20201210, *dates[1:]]
        model = Mock(base=base, full_name='nn@astgnn@test', is_short_test=False)
        model.archive.return_value = base / 'archive'
        config = Mock(beg_date=dates[0], model_num_list=[0], submodels=['best'], Param={}, input_hidden_types=[],
                      module_type='nn', boost_head_config=None, callbackes=[])
        config.model_config = MagicMock(beg_date=dates[0], end_date=dates[-1], input_type='data')
        weights = base / 'archive/0/20191217/best/state_dict.pt'
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b'weights')
        partial = base / 'archive/0/20201214/best/state_dict.pt'
        partial.parent.mkdir(parents=True)
        with (patch.object(model_update, 'ModelConfig', return_value=config),
              patch.object(model_update.CALENDAR, 'td', side_effect=lambda day: day),
              patch.object(model_update.CALENDAR, 'range', return_value=sessions),
              patch.object(model_update.ModelLifecycle, 'training_nodes', return_value=dates),
              patch.object(Load, 'torch', side_effect=AssertionError('scan must not deserialize tensors'))):
            def scan():
                return model_update._scan(model, None, dates[-1], dates[-1], 20261231, None)

            blocked = scan()
            self.assertIn('20201214/best/state_dict.pt', blocked['reason'])
            self.assertEqual(blocked.get('input_issues', [])[0]['code'], 'incomplete_checkpoint')
            self.assertEqual(model_update_work.advance_model_update(blocked, automatic=True)['status'], 'blocked')
            earlier = model_update._scan(model, None, dates[-1], 20201210, 20261231, None)
            self.assertEqual(earlier['reason'], 'due')
            self.assertNotIn('input_issues', earlier)
            self.assertNotIn('resume_verified', earlier)
            self.assertIn(20201210, earlier['missing_tests'])
            with (patch.object(model_update_work, 'enabled', return_value=True),
                  patch.object(model_update, 'scan_model_updates', return_value=[blocked])):
                self.assertIsNone(model_update_work.candidate(RunStore(base / 'runs.sqlite'), 'unified'))
            partial.touch()
            self.assertIn('input_issues', scan())
            partial.write_bytes(b'restored')
            due = scan()
            self.assertNotIn('input_issues', due)
            self.assertTrue(due.get('resume_verified'))
            self.assertEqual(due['reason'], 'due')
            self.assertEqual(due['missing_nodes'], [20211210])
            with (patch.object(model_update_work, 'enabled', return_value=True),
                  patch.object(model_update, 'scan_model_updates', return_value=[due])):
                candidate = model_update_work.candidate(RunStore(base / 'runs.sqlite'), 'unified',
                                                        selected=model.full_name)
                self.assertIsNotNone(candidate)

    def test_fixed_source_error_exits_without_generic_retry(self):
        from src.ops.scheduling import recovery
        from src.res.model.lifecycle.hidden_source import HiddenSourceError, HiddenSourceIssue

        issue = HiddenSourceIssue('retired', 'boost@lgbm@old', 'original', 'fit',
                                  'Build retired', 'Create a new build')
        request = {'id': 'run', 'model_plan': {'model': 'nn@gru@downstream'}}
        with (patch.object(model_update_work, 'advance_model_update', side_effect=HiddenSourceError(issue)),
              patch.object(recovery, 'record') as record):
            self.assertEqual(model_update_work.execute(request, Mock()), 75)
        evidence = record.call_args.kwargs
        self.assertEqual(evidence['script_outcome'], 'blocked')
        with patch.object(recovery, 'evidence', return_value=evidence):
            row = {'id': 'run', 'returncode': 75, 'task_kind': model_update_work.TASK}
            self.assertEqual(recovery.exit_reason(Mock(), row), 'model_inputs_blocked')
            self.assertFalse(recovery.recovery_plan(Mock(), row, {})['retry'])

    def test_nonproduction_skips_blocked_build_and_admits_another(self):
        from src.ops.scheduling.run_store import RunStore

        plans = [
            {'model': 'blocked', 'reason': 'retired', 'input_issues': [{'code': 'retired'}],
             'gap_sessions': 7, 'build': 'retired-build', 'target': 20261210},
            {'model': 'ready', 'reason': 'due', 'gap_sessions': 6, 'build': 'new', 'target': 20261210,
             'missing_nodes': [], 'missing_tests': [20261210], 'pending_metrics': []},
        ]
        with (TemporaryDirectory() as temporary,
              patch.object(model_update_work, 'enabled', return_value=True),
              patch.object(model_update, 'scan_model_updates', return_value=plans)):
            candidate = model_update_work.candidate(RunStore(Path(temporary) / 'runs.sqlite'), 'unified')
        assert candidate is not None
        self.assertEqual(candidate['task'], 'ready')

    def test_rollback_hold_applies_to_rediscovered_builds_and_queued_requests(self):
        from src.ops.scheduling import recovery, training_maintenance
        from src.ops.scheduling.run_store import RunStore

        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'maintenance-resumes'
            folder.mkdir()
            (folder / 'held-ticket.json').write_text(json.dumps({
                'entry': 'model_update', 'model_build': 'existing-build', 'blocked_by_data_rollback': 'rollback',
            }))
            due = {'model': 'nn@gru@fixture', 'build': 'existing-build', 'reason': 'due', 'gap_sessions': 8,
                   'target': 20261211, 'missing_nodes': [], 'missing_tests': [20261211], 'pending_metrics': []}
            with (patch.object(training_maintenance, 'runtime_dir', return_value=root),
                  patch.object(model_update_work, 'enabled', return_value=True),
                  patch.object(model_update, 'scan_model_updates', return_value=[due]),
                  patch.object(model_update_work, 'advance_model_update') as advance,
                  patch.object(recovery, 'record') as event):
                store = RunStore(root / 'runs.sqlite')
                self.assertIsNone(model_update_work.candidate(store, 'unified', selected=due['model']))
                self.assertEqual(model_update_work.execute({'id': 'queued', 'model_plan': due}, store), 75)
                advance.assert_not_called()
                self.assertEqual(event.call_args.kwargs['script_outcome'], 'deferred')
                due['build'] = 'rebuilt'
                self.assertIsNotNone(model_update_work.candidate(store, 'unified', selected=due['model']))

    def test_worker_reopens_absolute_path_from_test_ticket(self):
        from src.shared.model_update_activity import AutomaticUpdateWaiting
        from src.proj import PATH
        from src.res.model.training.trainer import ModelTrainer
        from src.res.model.core.model_path import ModelPath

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
                scan.return_value = [{'target': 0, 'build': '', 'reason': 'temporary read error'}]
                with self.assertRaises(AutomaticUpdateWaiting):
                    model_update_work.resume({'model_path': str(model.base), 'end': 20261204,
                                              'model_build': 'original'})
                go.assert_called_once()

    def test_non_production_alignment_never_enables_plots(self):
        from src.ops.scheduling import training_scheduler
        from src.res.model.training.trainer import ModelTrainer

        plan = model_update.ModelUpdate(model='nn@gru@test', build='build', production=False, target=20261204,
                                       limiting_dates={}, ready_through=20261204, missing_nodes=[],
                                       missing_tests=[20261204], pending_metrics=[], gap_sessions=1, reason='due')
        model = Mock(base=Path('test'), full_name=plan['model'], is_short_test=False)
        with (patch('src.res.model.core.model_path.ModelPath', return_value=model),
              patch.object(model_update.ModelLifecycle, 'lock', return_value=nullcontext()),
              patch.object(model_update, 'scan_model_updates', return_value=[plan]),
              patch.object(training_scheduler, 'admit', return_value=nullcontext()),
              patch.object(ModelTrainer, 'GO') as go):
            self.assertEqual(model_update_work.advance_model_update(plan, test_plot=True)['status'], 'success')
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

    def test_registered_scan_keeps_preceding_node_and_recovers_missing_reports(self):
        from src.res.model.evaluation.resume_evaluation import EvaluationResume

        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            dates = [20261201, 20261202, 20261203, 20261204, 20261207]
            model = Mock(base=base, full_name='nn@gru@test', is_short_test=False)
            model.archive.return_value = base / 'archive'
            config = Mock(beg_date=dates[0], model_num_list=[0], submodels=['best'], Param={}, input_hidden_types=[],
                          module_type='nn', boost_head_config=None, callbackes=['BasicTestResult'])
            config.model_config = MagicMock(beg_date=dates[0], end_date=dates[-1], input_type='final')
            weights = base / 'archive/0/20261203/best/state_dict.pt'
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b'weights')
            prediction = base / 'snapshot/pred_recorder/preds/0.20261203.20261204.20261207.feather'
            prediction.parent.mkdir(parents=True)
            pd.DataFrame({'date': dates[-2:], 'submodel': ['best', 'best']}).to_feather(prediction)
            with (patch.object(model_update, 'ModelConfig', return_value=config),
                  patch.object(model_update.CALENDAR, 'td', side_effect=lambda day: day),
                  patch.object(model_update.CALENDAR, 'range', return_value=dates),
                  patch.object(model_update.ModelLifecycle, 'training_nodes', return_value=dates[::2][:2])):
                plan = model_update._scan(model, None, dates[-1], dates[-1], 20261231, {'start': dates[-2]})
                EvaluationResume.mark_writing(base, [(dates[-3], 0)])
                interrupted = model_update._scan(model, None, dates[-1], dates[-1], 20261231, {'start': dates[-2]})
        self.assertEqual(interrupted['missing_tests'], dates[-2:])
        self.assertEqual(interrupted['reason'], 'due')
        self.assertEqual(plan['missing_nodes'], [])
        self.assertEqual(plan['missing_tests'], [])
        self.assertEqual(plan.get('training_start'), 20261203)
        self.assertEqual(plan['pending_metrics'], [20261204, 20261207])
        self.assertEqual(plan['reason'], 'due')

    def test_legacy_metrics_only_list_mature_dates_without_saved_results(self):
        from src.res.model.callback.test.basic import BasicTestResult

        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            stats = base / 'snapshot/basic_test/test_by_date.feather'
            stats.parent.mkdir(parents=True)
            record = {'model_num': [0], 'submodel': ['best'], 'date': [20261110]}
            pd.DataFrame(record | {name: [0.5] for name in BasicTestResult._stat_cols}).to_feather(stats)
            report = base / 'results/basic_test.xlsx'
            report.parent.mkdir()
            report.touch()
            config = Mock(callbackes=['BasicTestResult'], model_num_list=[0], submodels=['best'])
            dates = [20261110, 20261111, 20261208]
            with patch.object(model_update.CALENDAR, 'td', return_value=20261124):
                result = model_update._metric_gaps(config, base, dates, {}, 20261209)
            self.assertEqual(result, [20261111])

    def test_saved_ceiling_explicit_target_and_production_exemption(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            model = Mock(base=base, full_name='nn@gru@test', is_short_test=False)
            config = Mock(input_hidden_types=[])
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
        from src.ops.scheduling.run_store import RunStore

        def plan(name: str, gap: int, reason='due'):
            return {'model': name, 'build': name, 'target': 20261204, 'missing_nodes': [],
                    'missing_tests': list(range(gap)), 'pending_metrics': [], 'gap_sessions': gap,
                    'reason': reason}

        plans = [plan('five', 5), plan('six', 6), plan('unready', 8, 'waiting for model inputs')]
        installed = {'watchdog': {'jobs': {model_update_work.TASK: {'enabled': True}}}}
        with (TemporaryDirectory() as temporary,
              patch.object(model_update_work, 'installed_config', return_value=installed),
              patch.object(model_update, 'scan_model_updates', return_value=plans) as scan):
            store = RunStore(Path(temporary) / 'runs.sqlite')
            self.assertIsNone(model_update_work.candidate(store, 'legacy'))
            scan.assert_not_called()
            self.assertIsNone(model_update_work.candidate(store, 'unified', selected='five'))
            result = model_update_work.candidate(store, 'unified')
            assert result is not None
            self.assertEqual(result['task'], 'six')
            self.assertEqual(result['training_priority'], 'non_production')

    def test_same_gap_retries_after_cooldown_with_a_limit_and_preserves_operator_stop(self):
        from src.ops.scheduling.run_store import RunStore
        from src.ops.scheduling.recovery import record

        plan = {'model': 'six', 'build': 'build', 'target': 20261204, 'missing_nodes': [],
                'missing_tests': list(range(6)), 'pending_metrics': [], 'gap_sessions': 6, 'reason': 'due'}
        with (TemporaryDirectory() as temporary,
              patch.object(model_update_work, 'enabled', return_value=True),
              patch.object(model_update, 'scan_model_updates', return_value=[plan]),
              patch('src.ops.scheduling.idle_worklist.settings',
                    return_value={'recovery_delay_seconds': 60, 'recovery_max_retries': 1,
                                  'recovery_min_available_memory_percent': 0})):
            store = RunStore(Path(temporary) / 'runs.sqlite')
            first = model_update_work.candidate(store, 'unified')
            assert first is not None
            now = time.time()
            first.update(id='original', owner='idle_worklist', phase='error', started_at=now - 1,
                         finished_at=now, returncode=1)
            store.put(first)
            record(store, 'original', script_outcome='error')
            self.assertIsNone(model_update_work.candidate(store, 'unified'))
            first['finished_at'] = now - 61
            store.put(first)
            retry = model_update_work.candidate(store, 'unified')
            assert retry is not None
            self.assertEqual((retry['parent_run_id'], retry['retry_index']), ('original', 1))
            for stop in ({'retry_index': 1}, {'returncode': -15}, {'suppress_auto_recovery': True}):
                store.put(first | stop)
                self.assertIsNone(model_update_work.candidate(store, 'unified'))
