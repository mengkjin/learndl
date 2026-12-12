"""Check that stock JEPA's forward bars are training-only and independent of its prior."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Literal, cast
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.data import DataBlock
from src.data.preprocess.core import TRADE_FEAT
from src.data.preprocess.jepa import rolling_prior
from src.proj import CALENDAR
from src.res.model.util.config import ModelConfig
from src.res.model.util.data.data_module import DataModule
from src.res.model.util.data.module_data import ModuleData

__all__ = []


class JepaDataTest(TestCase):
    def module(
        self, stage: Literal['fit', 'predict', 'test', 'retrospective'] = 'fit', *, purge: int = 21,
        model: str = 'stock_jepa', variants: tuple[str, ...] = (),
    ) -> DataModule:
        d0 = 4
        n = 68
        days = d0 + (145 if stage == 'fit' else 121)
        dates = CALENDAR.range(20230101, 20231231)[:days]
        stocks = np.arange(n)
        generator = torch.Generator().manual_seed(371)
        day = torch.rand(n, days, 1, 6, generator=generator) + 10
        y = torch.randn(n, days, 1, 1, generator=generator)
        if stage == 'fit':
            # One unlabeled stock is still part of the prior's estimation universe.
            y[3, d0 + 120] = torch.nan
            # The first validation slot is empty. The purge boundary must not move.
            y[:, d0 + 142] = torch.nan
            # A missing close can be filled in later inputs, never in the target.
            day[5, d0 + 125, 0, 1] = torch.nan
        else:
            y[:] = torch.nan
        labels = ['std_lag1_5']
        data = ModuleData.initialize(['day'], labels, 'fit')
        data.blocks['day'] = DataBlock(day, stocks, dates, list(TRADE_FEAT))
        data.blocks['y'] = DataBlock(y, stocks, dates, labels)
        data.label_coverage = y.squeeze(2).isfinite()
        config = SimpleNamespace(
            module_type='nn', model_module=model, input_data_types=['day'], input_keys_all={'data': ['day']},
            input_final_types=[], input_data_prenorm={}, input_verify_x_max_nan_ratio=0.1,
            input_verify_x_autofill={}, seq_steps={'day': 1}, seq_lens={'day': 121}, labels=labels,
            label_normalization='standardize_first', sample_method='sequential', shuffle_option='static',
            train_ratio=0.5, batch_size=10000, mem_storage=True, gc_collect_each_model=False,
            weight_scheme=lambda *_: 'equal', Param={'train.dataloader.purge_horizon': purge},
            device=torch.device('cpu'),
        )
        if variants:
            config.model_param = [{'variant': variant} for variant in variants]
        module = DataModule(cast(ModelConfig, config), vb_level='never')
        module.datas = data
        module.setup_new_param(stage, param={}, model_date=int(dates[-1]))
        module.labels = y.squeeze(2)
        module.d0, module.d1 = d0, days
        module.step_idx = torch.tensor([120, 121, 122, 142, 143, 144] if stage == 'fit' else [120])
        return module

    def test_train_uses_full_history_and_raw_future_before_validation(self):
        module = self.module()
        with patch.object(module.data_operator, 'fill_y_zero_no_trade', side_effect=AssertionError):
            module.setup_loader_static()
        self.assertEqual(len(module.train_dataloader()), 1)
        batch = module.train_dataloader()[0]
        rows = batch.i[:, 0]
        self.assertNotIn(3, rows.tolist())
        day = module.datas.x['day'].values[:, module.d0:, 0]
        torch.testing.assert_close(batch.x, day[rows, :121])
        torch.testing.assert_close(batch['jepa_prior'], rolling_prior(day[:, :121])[rows])
        torch.testing.assert_close(batch['jepa_future'], day[rows, 121:142], equal_nan=True)
        self.assertTrue(batch['jepa_future'][rows == 5, 4, 1].isnan().all())
        moved = module.transfer_batch_to_device(batch, torch.device('meta'))
        self.assertEqual(moved['jepa_prior'].device.type, 'meta')
        self.assertEqual(moved['jepa_future'].device.type, 'meta')
        self.assertEqual(len(module.val_dataloader()), 2)
        for valid in module.val_dataloader():
            self.assertEqual(set(valid.kwargs), {'jepa_prior'})

    def test_unlabeled_last_day_needs_no_future_bars(self):
        for stage in ('predict', 'test', 'retrospective'):
            with self.subTest(stage=stage):
                module = self.module(stage)
                with patch.object(module.data_operator, 'fill_y_zero_no_trade', side_effect=AssertionError):
                    module.setup_loader_static()
                batch = module.loader_dict[stage][0]
                self.assertTrue(batch.y.isnan().all())
                self.assertEqual(set(batch.kwargs), {'jepa_prior'})
                torch.testing.assert_close(batch['jepa_prior'], rolling_prior(batch.x))

    def test_guard_rejects_overlap_and_wrong_feature_order(self):
        with self.assertRaisesRegex(ValueError, 'validation boundary'):
            self.module(purge=20).setup_loader_static()
        module = self.module()
        module.datas.x['day'].feature = np.array(TRADE_FEAT[::-1])
        with self.assertRaisesRegex(ValueError, 'features in order'):
            module.setup_loader_static()

    def test_other_models_never_receive_jepa_inputs(self):
        module = self.module(model='gru')
        module.setup_loader_static()
        self.assertFalse(module.train_dataloader()[0].kwargs)

    def test_skip_unused_inputs_but_keep_union_for_a_sweep(self):
        with patch('src.data.preprocess.jepa.rolling_prior') as prior:
            for variant in ('direct', 'supervised'):
                module = self.module(variants=(variant,))
                module.setup_loader_static()
                expected = {'jepa_future'} if variant == 'direct' else set()
                self.assertEqual(set(module.train_dataloader()[0].kwargs), expected)
                self.assertFalse(module.val_dataloader()[0].kwargs)
            prior.assert_not_called()
        module = self.module(variants=('supervised', 'direct', 'dual'))
        module.setup_loader_static()
        self.assertEqual(set(module.train_dataloader()[0].kwargs), {'jepa_future', 'jepa_prior'})
        self.assertEqual(set(module.val_dataloader()[0].kwargs), {'jepa_prior'})
