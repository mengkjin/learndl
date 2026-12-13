"""Check causal MASTER index features and date-shared batches without a live database."""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data import DataBlock
from src.data.preprocess import PrePros, SpecialDataSet
from src.proj import CALENDAR, DB
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.data.data_module import DataModule
from src.res.model.runtime.data.module_data import ModuleData

__all__ = []


class MasterMarketTest(TestCase):
    def setUp(self):
        self.dates = CALENDAR.range(20230103, 20231229)[:130]
        t = np.arange(len(self.dates), dtype=float)
        self.frames = {
            code: pd.DataFrame({'trade_date': self.dates, 'pct_chg': t + j, 'amount': 200 + t})
            for j, code in enumerate(('000300.SH', '000905.SH', '000852.SH'))
        }
        db = patch.object(DB, 'load', side_effect=self.read_index)
        db.start()
        self.addCleanup(db.stop)

    def read_index(self, source, key):
        self.assertEqual(source, 'index_daily')
        return self.frames[key].iloc[::-1]

    def test_formula_order_sparse_request_and_future_independence(self):
        self.assertNotIn('market63', PrePros.enabled_keys())
        block = SpecialDataSet.load('market63', dates=self.dates, secid=[10, 20])
        self.assertEqual(block.shape, (1, 130, 1, 63))
        self.assertEqual(len(set(block.feature)), 63)
        row = block.values[0, 59, 0]
        self.assertFalse(torch.isfinite(block.values[0, 58]).all())
        self.assertTrue(torch.isfinite(row).all())
        np.testing.assert_allclose(row[[0, 21, 42]].numpy(), [59, 60, 61])
        np.testing.assert_allclose(row[1:5].numpy(), [57, np.sqrt(2), 257 / 259 - 1, np.sqrt(2) / 259])
        np.testing.assert_allclose(row[17:19].numpy(), [29.5, float(np.std(np.arange(60)))])
        self.frames['000905.SH'].loc[60:, ['amount', 'pct_chg']] = 1.e8
        changed = SpecialDataSet.load('market63', dates=self.dates)
        torch.testing.assert_close(changed.values[:, :60], block.values[:, :60], equal_nan=True)
        self.assertFalse(torch.equal(changed.values[:, 60], block.values[:, 60]))
        single = SpecialDataSet.load('market63', dates=[int(self.dates[59])])
        torch.testing.assert_close(single.values[0, 0, 0], row)

    def test_gaps_nonpositive_amount_and_bad_schema(self):
        for missing in ('gap', 'zero', 'infinite'):
            with self.subTest(missing=missing):
                frame = self.frames['000300.SH'].copy()
                if missing == 'gap':
                    frame = frame.drop(60)
                else:
                    frame.loc[60, 'amount'] = 0 if missing == 'zero' else np.inf
                with patch.dict(self.frames, {'000300.SH': frame}):
                    block = SpecialDataSet.load('market63', dates=self.dates[[59, 60, 119, 120]])
                self.assertEqual(torch.isfinite(block.values[0, :, 0]).all(-1).tolist(), [True, False, False, True])
        frame = self.frames['000852.SH']
        self.frames['000852.SH'] = pd.concat([frame, frame.iloc[:1]])
        with self.assertRaisesRegex(ValueError, 'duplicate trading date'):
            SpecialDataSet.load('market63', dates=self.dates)
        self.frames['000852.SH'] = frame.drop(columns='amount')
        with self.assertRaisesRegex(ValueError, 'missing columns'):
            SpecialDataSet.load('market63', dates=self.dates)

    def test_real_batch_pipeline_preserves_one_row_and_skips_missing_context(self):
        self.frames['000905.SH'] = self.frames['000905.SH'].drop(61)
        dates = self.dates[57:65]
        stocks = np.arange(72)
        blocks = {
            key: DataBlock(torch.ones(72, len(dates), 1, 1), stocks, dates, np.array([feat]))
            for key, feat in [('day', 'close'), ('y', 'std_lag1_10')]
        }
        keys = ['day', 'market63']
        labels = ['std_lag1_10']
        data = ModuleData.initialize(keys, labels, vb_level='never')
        with (
            patch.object(data, 'target_start_end', return_value=(dates[0], dates[-1])),
            patch.object(data, 'load_preprocess_block', side_effect=lambda key, **kwargs: blocks[key]),
            patch.object(data, '_load_norms'),
        ):
            data.load()
        self.assertEqual(data.x['market63'].shape, (1, len(dates), 1, 63))
        config = SimpleNamespace(
            module_type='nn', input_data_types=keys, input_keys_all={'data': keys},
            input_final_types=[], input_data_prenorm={}, input_verify_x_max_nan_ratio=0.1,
            input_verify_x_autofill={}, seq_steps=dict.fromkeys(keys, 1),
            seq_lens={'day': 2, 'market63': 1}, labels=labels,
            sample_method='sequential', train_ratio=0.8, batch_size=10000,
            mem_storage=True, gc_collect_each_model=False, weight_scheme=lambda *_: 'equal',
            Param={},
        )
        module = DataModule(cast(ModelConfig, config), vb_level='never')
        module.datas = data
        with self.assertRaisesRegex(ValueError, 'algorithm overrides'):
            module.setup_new_param('test', param={'seqlens': {'market63': 2}}, model_date=int(dates[0]))
        module.setup_new_param('test', param={}, model_date=int(dates[0]))
        module.labels = data.y.values.squeeze(2)
        module.d0, module.d1 = 0, len(dates)
        module.step_idx = torch.arange(1, len(dates))
        module.setup_loader_static()
        self.assertEqual(module.loader_dates['test'], dates[2:4].tolist())
        batch = module.get_batch_input_of_date(int(dates[3]))
        self.assertEqual([tuple(v.shape) for v in batch.x], [(72, 2, 1), (1, 1, 63)])
        torch.testing.assert_close(batch.x[1], data.x['market63'].values[:, 3])
        with self.assertRaisesRegex(ValueError, 'single-date'):
            module.batch_data_x({'market63': data.x['market63'].values}, torch.arange(2), torch.tensor([2, 3]))
