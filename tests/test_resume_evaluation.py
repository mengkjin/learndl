"""Exercise test-only resume decisions with a pending metric on a fixed prediction date."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import pandas as pd
import torch

from src.data.util import DataBlock
from src.proj import CALENDAR, Const, DB
from src.res.model.callback.test.basic import BasicTestResult
from src.res.model.util.data.module_data import ModuleData
from src.res.model.util.trainer.resume_evaluation import EvaluationResume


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
        from src.res.model.util.trainer.deferred_saves import DeferredModelSaves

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

    def test_legacy_receipt_and_new_dates_select_full_test(self):
        self.trainer.config.end_date = 20170113
        result = self.plan()
        self.assertEqual(result.route, 'full')
        self.trainer.config.end_date = self.date
        result.path.write_text(json.dumps({'version': 0}))
        self.assertEqual(self.plan().route, 'full')

    def test_daily_force_check_reaches_build_planner_after_earlier_run(self):
        from src.api.pkgs import model as api
        recent = Mock(valid_value=True)
        with patch.object(api.DiskTTLCache, 'get', return_value=recent), patch.object(api, 'wrap_update') as dispatch:
            api.ModelAPI.resume_testing(force_resume=True, daily_update_component=True, test_plot=False)
            dispatch.assert_called_once_with(api.ModelTrainer.resume_testing, 'resume testing',
                                             force_resume=True, test_plot=False, wait_async_save=True)

    def test_configured_last_node_replay_uses_ordinary_test(self):
        with patch.object(type(Const.Model), 'resume_test_start', new_callable=PropertyMock, return_value='last_model_date'):
            self.assertEqual(self.plan().route, 'full')


    def test_node_coverage_requires_all_submodels_on_each_requested_date(self):
        from src.res.model.util.trainer.pred_recorder import PredRecorder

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
