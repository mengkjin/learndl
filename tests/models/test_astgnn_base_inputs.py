"""Verify signal-date CNE5 exposures and the effective universe for the three basic models."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Literal, cast
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.data import DataBlock
from src.proj import Const
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.data.data_module import DataModule
from src.res.model.runtime.data.module_data import ModuleData

__all__ = []


class AstgnnBaseInputsTest(TestCase):
    dates = np.array([20240102, 20240103, 20240104])
    stocks = np.arange(81)
    keys = ['day', 'indus', 'style']
    label = 'y_raw5@rtn_lag1_5'

    def blocks(self) -> dict[str, DataBlock]:
        n, t = len(self.stocks), len(self.dates)
        factors = Const.Factor.RISK
        style = torch.ones(n, t, 1, len(factors.style))
        style[..., 0] = torch.arange(n)[:, None, None] + torch.arange(t)[None, :, None]
        style[0, 1, 0, 0] = torch.nan
        indus = torch.zeros(n, t, 1, len(factors.indus))
        indus[..., 0] = 1
        indus[1, 1] = torch.nan
        indus[2, 1] = 0
        indus[3, 1, 0, 1] = 1
        indus[4, 1, 0, :2] = 0.5
        # Reverse the column order to exercise the names on an actual loaded block.
        day = torch.arange(1., t + 1).reshape(1, t, 1, 1).expand(n, -1, -1, -1).clone()
        y = torch.arange(n - 1, dtype=torch.float32).reshape(-1, 1, 1, 1).expand(-1, t - 1, 1, 1)
        return {
            'day': DataBlock(day, self.stocks, self.dates, ['close']),
            'indus': DataBlock(indus.flip(-1), self.stocks, self.dates, factors.indus[::-1]),
            'style': DataBlock(style.flip(-1), self.stocks, self.dates, factors.style[::-1]),
            'y_raw5': DataBlock(y, self.stocks[:-1], self.dates[:-1], ['rtn_lag1_5']),
        }

    def load(self, blocks: dict[str, DataBlock], stage: Literal['fit', 'predict'] = 'predict') -> ModuleData:
        data = ModuleData.initialize(self.keys, [self.label], stage, require_observed_risk=True,
                                     vb_level='never')
        with (
            patch.object(data, 'target_start_end', return_value=(self.dates[0], self.dates[-1])),
            patch.object(data, 'load_one', side_effect=lambda key, **_: blocks[key]),
            patch.object(data, '_load_norms'),
        ):
            data.load()
        return data

    def batch_module(self, data: ModuleData, stage: Literal['fit', 'predict']) -> DataModule:
        config = SimpleNamespace(
            module_type='nn', input_data_types=self.keys, input_keys_all={'data': self.keys},
            input_final_types=[], input_data_prenorm={}, input_verify_x_max_nan_ratio=0.1,
            input_verify_x_autofill={}, seq_steps=dict.fromkeys(self.keys, 1),
            seq_lens={'day': 2, 'style': 2, 'indus': 1}, labels=[self.label], label_normalization='standardize_first',
            sample_method='sequential', shuffle_option='static', train_ratio=0.8, batch_size=10000,
            mem_storage=True, gc_collect_each_model=False, weight_scheme=lambda *_: 'equal', Param={},
        )
        module = DataModule(cast(ModelConfig, config), vb_level='never')
        module.datas = data
        module.setup_new_param(stage, param={}, model_date=int(self.dates[0]))
        module.labels = module.data_operator.standardize_y(data.y.values.squeeze(2), no_weight=True)[0]
        module.d0, module.d1 = 0, len(self.dates)
        module.step_idx = torch.tensor([1, 2])
        module.setup_loader_static()
        return module

    def test_projection_rows_and_labels_in_real_predict_batch(self):
        data = self.load(self.blocks())
        np.testing.assert_array_equal(data.secid, self.stocks)
        np.testing.assert_array_equal(data.x['style'].feature, Const.Factor.RISK.style)
        np.testing.assert_array_equal(data.x['indus'].feature, Const.Factor.RISK.indus)
        assert data.observed_risk is not None
        self.assertFalse(data.observed_risk[:5, 1].any())
        self.assertTrue(data.observed_risk[5:, 1].all())
        # History fill is useful to the GRU but must not restore projection eligibility.
        self.assertTrue(torch.isfinite(data.x['style'].values[0, 1]).all())
        module = self.batch_module(data, 'predict')
        batch = module.get_batch_input_of_date(int(self.dates[1]))
        self.assertEqual(batch.i[:, 0].tolist(), self.stocks[5:].tolist())
        torch.testing.assert_close(batch.x[2][:, -1, 0], torch.arange(6, 82, dtype=torch.float32))
        observed = torch.arange(5, 80, dtype=torch.float32)
        torch.testing.assert_close(batch.y[:-1, 0], (observed - observed.mean()) / observed.std(correction=0))
        self.assertTrue(torch.isnan(batch.y[-1]).all())
        last = module.get_batch_input_of_date(int(self.dates[-1]))
        self.assertTrue(torch.isnan(last.y).all())
        self.assertEqual(len(last.i), len(self.stocks))

    def test_training_projects_only_labeled_stocks_with_observed_exposures(self):
        module = self.batch_module(self.load(self.blocks(), 'fit'), 'fit')
        batch = module.loader_dict['train'][0]
        self.assertEqual(batch.i[:, 0].tolist(), self.stocks[5:-1].tolist())
        values = torch.as_tensor(batch.i[:, 0], dtype=torch.float32)
        torch.testing.assert_close(batch.y[:, 0], (values - values.mean()) / values.std(correction=0))

    def test_empty_future_labels_and_missing_schema(self):
        blocks = self.blocks()
        blocks['y_raw5'] = DataBlock()
        data = self.load(blocks)
        self.assertTrue(data.y.values.isnan().all())
        self.assertFalse(data.label_coverage.any())
        blocks = self.blocks()
        blocks['style'] = blocks['style'].align_feature(['beta'])
        with self.assertRaisesRegex(ValueError, 'CNE5 exposure columns'):
            self.load(blocks)
