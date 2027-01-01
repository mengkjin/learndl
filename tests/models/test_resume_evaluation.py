"""Exercise test-only resume decisions with a pending metric on a fixed prediction date."""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import pandas as pd
import torch

from src.data.util import DataBlock
from src.proj import CALENDAR, Const, DB, Save
from src.res.portfolio.construction.builder import FMP_RESUME_VERSION
from src.res.model.callback.test.basic import BasicTestResult
from src.res.model.callback.test.detail import DetailedAlphaAnalysis
from src.res.model.data.module_data import ModuleData
from src.res.model.evaluation.resume_evaluation import EvaluationResume

__all__ = []


class ResumeEvaluationTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.date = 20170112
        self.patch(CALENDAR, 'updated', return_value=20170203)
        self.patch(type(Const.Model), 'resume_test', new_callable=PropertyMock, return_value=True)
        self.patch(type(Const.Model), 'resume_test_start', new_callable=PropertyMock, return_value='last_pred_date')
        self.patch(DataBlock, 'path_preprocess', return_value=root / 'Y.mmap')
        self.patch(DB, 'path', side_effect=lambda src, key, day: root / f'{key}.{day}')
        self.raw = DB.path('labels', 'ret10_lag', self.date)
        basic = Mock(spec=BasicTestResult)
        basic.snap_folder = root / 'snapshot/basic_test'
        basic.snap_folder.mkdir(parents=True)
        basic.path_test_df = basic.snap_folder / 'test_by_date.feather'
        basic.path_result = root / 'basic.xlsx'
        basic.pending_dates = BasicTestResult.pending_dates
        basic.stat_cols = list(BasicTestResult._stat_cols)
        basic.EVAL_LABELS = BasicTestResult.EVAL_LABELS
        scores = pd.DataFrame([dict(model_num=0, model_date=20170103, submodel='best', date=self.date,
                                    **dict.fromkeys(basic.stat_cols, np.nan))])
        scores.to_feather(basic.path_test_df)
        preds = root / 'snapshot/pred_recorder/preds'
        preds.mkdir(parents=True)
        self.pred_path = preds / '0.20170103.20170112.20170112.feather'
        scores[['submodel','date']].to_feather(self.pred_path)
        config = SimpleNamespace(Param={}, algo_config=SimpleNamespace(Param={}), value_dict={},
                                 input_hidden_types=[],
                                 module_type='nn', beg_date=self.date, end_date=self.date,
                                 model_num_list=[0], submodels=['best'], is_resuming=True)
        self.trainer = SimpleNamespace(config=config, callback=SimpleNamespace(callbacks=[basic]),
                                       base_path=SimpleNamespace(base=root), use_data='both',
                                       test_plot=False, test_plot_written=False, queue_of_stages=['data','test'],
                                       data=SimpleNamespace(test_full_dates=np.array([self.date])),
                                       record=SimpleNamespace(folder_preds=preds, retrained_models=[]), logger=Mock())
        self.basic = basic
        initial = EvaluationResume(self.trainer)
        initial.finish()
        self.assertTrue(initial.path.is_file())

    def patch(self, target, name, **kwargs):
        patcher = patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def plan(self):
        evaluation = EvaluationResume(self.trainer)
        evaluation.plan()
        return evaluation

    def test_delayed_receipt_uses_original_paths_and_dates_after_trainer_reuse(self):
        from src.res.model.training.deferred_saves import DeferredModelSaves

        evaluation = EvaluationResume(self.trainer)
        evaluation.path.unlink()
        saves = DeferredModelSaves()
        self.trainer.deferred_saves = saves
        self.trainer.test_pdf_future = None
        evaluation.finish()
        self.assertFalse(evaluation.path.exists())
        self.trainer.record.folder_preds = self.pred_path.parent / 'other-model'
        self.trainer.data.test_full_dates[:] = 19990101
        self.trainer.use_data = 'predict'
        self.basic.path_test_df = self.pred_path.parent / 'other-basic.feather'
        self.trainer.test_plot_written = True
        saves.finish(model_succeeded=True)
        receipt = json.loads(evaluation.path.read_text())
        self.assertEqual(receipt['dates'], [self.date])
        self.assertFalse(receipt['plot_current'])
        self.assertEqual(list(receipt['coverage']), [str(self.pred_path.relative_to(evaluation.base))])

    def test_no_work_without_touching_predictions_or_labels(self):
        with patch.object(pd, 'read_feather', side_effect=AssertionError('payload read')), \
             patch.object(ModuleData, 'load_one', side_effect=AssertionError('label read')):
            self.assertEqual(self.plan().route, 'none')

    def test_missing_receipt_recovers_only_verified_fmp_prefix(self):
        root = self.trainer.base_path.base
        (root / 'snapshot/test_resume.json').unlink()
        dates = np.array([20170104, 20170105, 20170106, 20170109, 20170110, 20170111,
                          20170112, 20170113, 20170116, 20170117, 20170118, 20170119, 20170120])
        history = dates[:-1]
        detail = Mock(spec=DetailedAlphaAnalysis)
        detail.fmp_tasks = ['t50']
        detail.snap_folder = root / 'snapshot/detailed_alpha'
        detail.path_result_data = root / 'results/detailed_alpha_data.tar'
        detail.config = self.trainer.config
        detail.test_dates = dates
        detail.record = self.trainer.record
        detail.get_factor.side_effect = lambda ds: ds
        self.trainer.callback.callbacks.append(detail)
        self.trainer.config.submodels = ['best', 'swabest']
        self.trainer.config.resumed_max_pred_date = history[-1]
        self.trainer.record.test_predictions_purged = False
        self.trainer.record.folder_avg_preds = root / 'avg'
        self.trainer.record.folder_avg_preds.mkdir()
        scores = pd.MultiIndex.from_product([history, self.trainer.config.submodels],
                                             names=['date', 'submodel']).to_frame(index=False)
        scores.to_feather(self.pred_path)
        scores.to_feather(self.trainer.record.folder_avg_preds / 'avg.feather')
        fmp = detail.snap_folder / 't50_fmp_test' / FMP_RESUME_VERSION
        (fmp / 'portfolio').mkdir(parents=True)
        (fmp / 'account').mkdir()
        self.patch(type(Const.Model), 'resume_fmp', new_callable=PropertyMock, return_value='trailing_5')
        for submodel in self.trainer.config.submodels:
            stem = f'top.{submodel}.univ.top_50.lag0'
            pd.DataFrame({'date': history}).to_feather(fmp / 'portfolio' / f'{stem}.feather')
            Save.dfs({'basic': pd.DataFrame({'model_date': history[:-1]})}, fmp / 'account' / f'{stem}.tar')
        self.assertEqual(self.plan().route, 'full')
        self.assertFalse(detail.force_full_fmp)
        np.testing.assert_array_equal(DetailedAlphaAnalysis.get_factor_for_fmp_test(detail), dates[-6:])

        cached = self.plan()
        for day in (dates[-3], dates[-1]):
            cached.path.write_text(json.dumps({'version': 2, 'coverage': {}, 'dates': [int(day)],
                                               'outputs': {}}))
            self.plan()
            np.testing.assert_array_equal(DetailedAlphaAnalysis.get_factor_for_fmp_test(detail), dates[-6:])
        cached.path.write_text(json.dumps({
            'version': 2, 'coverage': {}, 'dates': history.tolist(), 'outputs': cached.outputs(),
        }))

        # The stale receipt sees a new account file. Its max date still agrees after removing an interior date from just one account.
        account = fmp / 'account' / 'top.swabest.univ.top_50.lag0.tar'
        Save.dfs({'basic': pd.DataFrame({'model_date': np.delete(history[:-1], 8)})}, account, overwrite=True)
        self.plan()
        np.testing.assert_array_equal(DetailedAlphaAnalysis.get_factor_for_fmp_test(detail), dates[3:])
        self.trainer.record.test_predictions_purged = True
        np.testing.assert_array_equal(DetailedAlphaAnalysis.get_factor_for_fmp_test(detail), dates)
        self.trainer.record.test_predictions_purged = False
        backup = account.rename(account.with_suffix('.bak'))
        self.plan()
        self.assertTrue(detail.force_full_fmp)
        backup.rename(account)
        self.pred_path.touch()
        self.plan()
        self.assertTrue(detail.force_full_fmp)

    def test_weight_file_conflict_marks_the_affected_node(self):
        evaluation = self.plan()
        weight = evaluation.base / 'archive/0/20170103/best/model.pt'
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b'replacement')
        evaluation = self.plan()
        self.assertEqual(evaluation.route, 'full')
        self.assertEqual(self.trainer.record.retrained_models, [(20170103, 0)])
        evaluation.begin()
        self.assertEqual(EvaluationResume.interrupted_nodes(evaluation.base), [(20170103, 0)])

    def test_stale_cached_dates_use_actual_portfolio_dates_in_either_direction(self):
        evaluation = self.plan()
        receipt = json.loads(evaluation.path.read_text())
        for day in (self.date - 1, self.date + 1):
            evaluation.path.write_text(json.dumps(receipt | {'dates': [day]}))
            self.assertEqual(self.plan().route, 'full')

    def test_basic_report_discards_invalidated_rows_even_without_new_labels(self):
        basic = self.basic
        basic.config = self.trainer.config
        basic.indent = basic.vb_level = 0
        basic.record = Mock(retrained_models=[(self.date - 1, 0)])
        basic.record.get_preds.return_value = pd.DataFrame({'pred': []})
        basic.test_full_dates = np.array([self.date])
        basic.test_df_cols = list(pd.read_feather(basic.path_test_df).columns)
        with patch.object(Save, 'df') as save:
            self.assertTrue(BasicTestResult.complete_test_df(basic).empty)
            self.assertTrue(save.call_args.args[0].empty)

    def test_training_and_test_share_receipt_and_restart_from_recorded_node(self):
        from src.proj.db.io.async_saver import AsyncSaver
        from src.res.model.training.base_trainer import BaseTrainer

        trainer = Mock(spec=BaseTrainer, deferred_saves=None, _resume_build=None, **vars(self.trainer))
        trainer.config.model_name = 'example'
        base = trainer.base_path.base
        receipt = base / 'snapshot/test_resume.json'
        trainer.stage_setup = trainer.stage_summary = Mock()
        trainer.data.clear_disk_batches = Mock()
        trainer.model_phase_log = Mock(side_effect=lambda _: nullcontext())
        trainer.model_date, trainer.model_num = 20170103, 0
        trainer.stage_data = Mock()
        trainer.stage_fit = Mock(side_effect=lambda: BaseTrainer.on_before_dump_model(trainer))

        def observe_test():
            self.assertEqual(EvaluationResume.interrupted_nodes(base), [(20170103, 0)])
            self.assertNotIn('version', json.loads(receipt.read_text()))

        def fail_async_write():
            def write():
                raise OSError('prediction write failed')
            future = AsyncSaver.submit(write)
            self.assertIsInstance(future.exception(), OSError)

        trainer.stage_test = Mock(side_effect=observe_test)
        with (patch('src.ops.scheduling.training_scheduler.available', return_value=False),
              patch('src.ops.artifact_exchange.research.model_run', return_value=nullcontext()),
              patch('src.proj.util.memory_tracker.ProcessMemoryTracker', return_value=nullcontext(Mock())),
              patch('src.res.model.lifecycle.manager.ModelLifecycle.lock', return_value=nullcontext()),
              patch('src.ops.scheduling.training_maintenance.validate_active_checkpoint', return_value=[]),
              patch('src.ops.scheduling.training_maintenance.checkpoint')):
            trainer.queue_of_stages = ['data', 'fit']
            BaseTrainer.main_process.__wrapped__(trainer)
            trainer.stage_test.assert_not_called()
            self.assertEqual(EvaluationResume.interrupted_nodes(base), [(20170103, 0)])
            trainer.queue_of_stages.append('test')
            trainer.stage_test.side_effect = InterruptedError('forced stop during test')
            with self.assertRaises(InterruptedError):
                BaseTrainer.main_process.__wrapped__(trainer)
            self.assertEqual(EvaluationResume.interrupted_nodes(base), [(20170103, 0)])
            self.assertEqual(trainer.record.retrained_models, [(20170103, 0)])
            trainer.record.retrained_models.clear()
            trainer.stage_test.side_effect = fail_async_write
            with self.assertRaisesRegex(OSError, 'prediction write failed'):
                BaseTrainer.main_process.__wrapped__(trainer)
            self.assertEqual(EvaluationResume.interrupted_nodes(base), [(20170103, 0)])
            trainer.record.retrained_models.clear()
            trainer.stage_test.side_effect = observe_test
            BaseTrainer.main_process.__wrapped__(trainer)
            self.assertEqual(json.loads(receipt.read_text())['dates'], [self.date])
            self.assertEqual(EvaluationResume.interrupted_nodes(base), [])
            self.assertEqual(trainer.record.retrained_models, [(20170103, 0)])

    def test_late_raw_file_still_needs_usable_evaluation_labels(self):
        self.raw.write_bytes(b'arrived')
        block = DataBlock(torch.full((1, 1, 1, 2), torch.nan), np.array([1]), np.array([self.date]),
                          np.array(BasicTestResult.EVAL_LABELS))
        with patch.object(ModuleData, 'load_one', return_value=block) as loader:
            evaluation = self.plan()
            self.assertEqual(evaluation.route, 'metrics')
            self.assertFalse(evaluation.metrics_available())
            loader.assert_called_once()
            evaluation.finish()
            self.assertEqual(self.plan().route, 'none')
            DataBlock.path_preprocess('y','fit').write_bytes(b'new label revision')
            block.values.fill_(1.)
            evaluation = self.plan()
            self.assertTrue(evaluation.metrics_available())
            np.testing.assert_array_equal(evaluation.metrics, [self.date])
            self.basic.write_summary.assert_not_called()

    def test_plot_request_or_missing_prediction_snapshot_selects_full_test(self):
        self.trainer.test_plot = True
        self.assertEqual(self.plan().route, 'full')
        self.trainer.test_plot = False
        self.pred_path.unlink()
        self.assertEqual(self.plan().route, 'full')

    def test_detail_requires_matching_report_and_receipt_before_skipping(self):
        from src.shared.model_report import write_report
        from src.shared.numeric.return_version import RETURN_VERSION

        root = self.trainer.base_path.base
        detail = Mock(spec=DetailedAlphaAnalysis)
        detail.fmp_tasks = []
        detail.factor_tasks = ['factor']
        detail.path_result_data = root / 'results/detailed_alpha_data.tar'
        detail.path_result_data.parent.mkdir()
        self.trainer.callback.callbacks.append(detail)
        self.trainer.record.folder_avg_preds = root / 'snapshot/pred_recorder/avg_preds'
        self.trainer.record.folder_avg_preds.mkdir()
        curve = {'factor@ic_curve': pd.DataFrame({'date': [self.date], 'ic': [.1]})}
        legacy_cache = root / 'snapshot/detailed_alpha/factor_perf_test/factor_stats/ic'
        legacy_cache.mkdir(parents=True)
        missing = EvaluationResume(self.trainer)
        from src.shared.numeric.return_version import MIXED_RETURN_VERSION
        self.assertEqual(missing.report_version, MIXED_RETURN_VERSION)
        with patch.dict(self.trainer.config.Param, {'input.factor_sequence.dataset': 'dataset'}):
            with self.assertRaisesRegex(ValueError, 'FactorSeq'):
                EvaluationResume(self.trainer)
        write_report(detail.path_result_data, curve)
        legacy = EvaluationResume(self.trainer)
        self.assertEqual(legacy.identity, missing.identity)
        legacy_cache.rmdir()
        saved = json.loads(legacy.path.read_text())
        saved.pop('return_version', None)
        saved.update(identity=legacy.identity, outputs=legacy.outputs())
        legacy.path.write_text(json.dumps(saved))
        self.assertEqual(self.plan().route, 'none')
        write_report(detail.path_result_data, curve | {
            'return_version': pd.DataFrame({'return_version': [RETURN_VERSION]})})
        evaluation = EvaluationResume(self.trainer)
        saved = json.loads(evaluation.path.read_text())
        saved.update(identity=evaluation.identity, outputs=evaluation.outputs())
        for version in (None, 'v1', RETURN_VERSION):
            if version is None:
                saved.pop('return_version', None)
            else:
                saved['return_version'] = version
            evaluation.path.write_text(json.dumps(saved))
            self.assertEqual(self.plan().route, 'none' if version == RETURN_VERSION else 'full')

    def test_legacy_receipt_and_new_dates_select_full_test(self):
        self.trainer.config.end_date = 20170113
        result = self.plan()
        self.assertEqual(result.route, 'full')
        self.trainer.config.end_date = self.date
        result.path.write_text(json.dumps({'version': 0}))
        self.assertEqual(self.plan().route, 'full')

    def test_hidden_versions_mark_only_changed_nodes_for_prediction_refresh(self):
        from src.res.model.evaluation.resume_evaluation import EvaluationResume

        receipt = object.__new__(EvaluationResume)
        overwritten = []
        receipt.trainer = SimpleNamespace(record=SimpleNamespace(retrained_models=overwritten))
        receipt.config = SimpleNamespace(model_num_list=[0, 1])
        receipt.identity_fields = []
        receipt.hidden_inputs = {'20240102': 'changed', '20240201': 'same'}
        receipt.invalidate_hidden_predictions({'hidden_inputs': {'20240102': 'before', '20240201': 'same'}})
        self.assertEqual(overwritten, [(20240102, 0), (20240102, 1)])

    def test_daily_force_check_resumes_only_factor_tests_after_earlier_run(self):
        from src.api.pkgs.model import ModelAPI
        from src.res.model.training.trainer import ModelTrainer
        recent = Mock(valid_value=True)
        with (patch('src.proj.util.filesys.ttl_cache.DiskTTLCache.get', return_value=recent),
              patch('src.ops.tasks.update_records.wrap_update') as dispatch):
            ModelAPI.resume_testing(force_resume=True, daily_update_component=True, test_plot=False)
            dispatch.assert_called_once_with(ModelTrainer.resume_testing, 'resume factor testing', models=False,
                                             force_resume=True, test_plot=False, wait_async_save=True)

    def test_configured_last_node_replay_uses_ordinary_test(self):
        with patch.object(type(Const.Model), 'resume_test_start', new_callable=PropertyMock, return_value='last_model_date'):
            self.assertEqual(self.plan().route, 'full')


    def test_node_coverage_requires_all_submodels_on_each_requested_date(self):
        from src.res.model.training.pred_recorder import PredRecorder

        dates = np.asarray([self.date - 1, self.date])
        config = SimpleNamespace(submodels=['best', 'swabest'])
        recorder = Mock(spec=PredRecorder, config=config)
        folder = self.pred_path.parent
        self.pred_path.unlink()
        path = folder / f'0.20170103.{dates[0]}.{dates[-1]}.feather'
        scores = pd.DataFrame({'date': [dates[0], dates[0], dates[-1], dates[-1]],
                               'submodel': ['best', 'best', 'best', 'swabest']})
        scores.to_feather(path)
        self.assertFalse(PredRecorder.complete_dates(recorder, folder, '0.20170103', dates))
        scores.loc[1, 'submodel'] = 'swabest'
        scores.to_feather(path)
        self.assertTrue(PredRecorder.complete_dates(recorder, folder, '0.20170103', dates))

    def test_preprocess_window_invalidates_when_mmap_is_rewritten(self):
        from src.data.preprocess.resume_window import publish_window, read_window
        from src.proj import Save

        path = self.pred_path.parent / 'day.mmap'
        dates = np.asarray([self.date - 1, self.date])
        secids = np.asarray([1, 2])
        features = np.asarray(['close'])
        values = np.zeros((2, 2, 1, 1), dtype=np.float32)
        index = {'date': dates, 'secid': secids, 'feature': features}
        Save.mmap(values, path, index=index)
        publish_window(path, values, dates, secids, features)
        first = read_window(path)
        assert first is not None
        values[0, 1] = 1
        Save.mmap(values, path, index=index)
        self.assertIsNone(read_window(path))
        publish_window(path, values, dates, secids, features)
        changed = read_window(path)
        assert changed is not None
        self.assertEqual(first[0]['dates'][str(dates[0])], changed[0]['dates'][str(dates[0])])
        self.assertNotEqual(first[0]['dates'][str(dates[1])], changed[0]['dates'][str(dates[1])])
