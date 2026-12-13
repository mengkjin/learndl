"""Check the two rankings obtained from the same decomposed ASTGNN checkpoint."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from src.res.model.callback.test.basic import basic_group_stats
from src.res.model.callback.test.detail import DetailedAlphaAnalysis
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.core import BatchInput, BatchOutput, BatchData
from src.res.model.runtime.prediction_scores import evaluation_score_names
from src.res.model.runtime.trainer.pred_recorder import PredRecorder


class AstgnnBaseScoresTest(TestCase):
    def test_rankic_and_portfolio_inputs_keep_both_scores_and_require_both_on_resume(self):
        n = 64
        date = 20240103
        y = torch.arange(n, dtype=torch.float32)[:, None]
        indices = torch.stack((torch.arange(n), torch.zeros(n, dtype=torch.long)), dim=1)
        batch = BatchData(
            BatchInput(y, y, None, indices, torch.ones(n, dtype=torch.bool), np.array([date]), np.arange(n)),
            BatchOutput((y, {'score_stock': -y})),
        )
        self.assertEqual(batch.output.pred.shape, (n, 1))
        self.assertEqual(list(batch.pred_df(label=False)), ['secid', 'date', 'pred.0', 'pred.1'])
        np.testing.assert_array_equal(batch.pred_df(colnames='production')['production'], y[:, 0])

        config = cast(ModelConfig, SimpleNamespace(model_module='astgnn_base',
                      model_param=[{'variant': 'decomposed'}], submodels=['best']))
        recorder = Mock(spec=PredRecorder, config=config, batch_output=batch.output, batch_data=batch,
                        model_date=20240102, model_num=0, model_submodel='best', batch_idx=0,
                        data=SimpleNamespace(test_full_dates=np.array([date])), pred_idx='batch', pred_dict={},
                        PRED_KEYS=PredRecorder.PRED_KEYS, PRED_IDXS=PredRecorder.PRED_IDXS, PRED_COLS=PredRecorder.PRED_COLS)
        PredRecorder.append_batch_preds(recorder)
        scores = recorder.pred_dict['batch']
        self.assertEqual(sorted(scores.submodel.unique()), ['best', 'best_stock'])
        for name, rankic in [('best', 1.), ('best_stock', -1.)]:
            frame = scores[scores.submodel == name].assign(rtn_lag1_10=y[:, 0], std_lag1_10=y[:, 0])
            self.assertAlmostEqual(basic_group_stats(frame)['rankic_rtn'], rankic)

        detail = Mock(spec=DetailedAlphaAnalysis, config=config, repair_dates=None)
        detail.record.get_avg_preds.return_value = scores
        detail.factor_names = evaluation_score_names(config)
        factor = DetailedAlphaAnalysis.get_factor(detail, np.array([date]))
        self.assertEqual(list(factor.factor_names), ['best', 'best_stock'])
        self.assertEqual(len(factor.alpha_models()), 2)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / f'0.20240102.{date}.{date}.feather'
            scores[scores.submodel == 'best'].to_feather(path)
            self.assertFalse(PredRecorder.complete_dates(recorder, folder, '0.20240102', np.array([date])))
            scores.to_feather(path)
            self.assertTrue(PredRecorder.complete_dates(recorder, folder, '0.20240102', np.array([date])))
        self.assertEqual(config.submodels, ['best'])

    def test_single_stock_prediction_and_regular_single_score_contract(self):
        batch = BatchData(
            BatchInput(torch.ones(1, 1), torch.zeros(1, 1), None, torch.zeros(1, 2, dtype=torch.int64),
                       torch.ones(1, dtype=torch.bool), np.array([20240103]), np.array([123])),
            BatchOutput(torch.ones(1, 1)),
        )
        self.assertEqual(batch.pred_df().to_dict('records'),
                         [{'secid': 123, 'date': 20240103, 'pred.0': 1., 'label': 0.}])
