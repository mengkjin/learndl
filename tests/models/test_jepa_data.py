"""Check that stock JEPA's forward bars are training-only and independent of its prior."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Literal, cast
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data import DataBlock
from src.data.preprocess.core import TRADE_FEAT
from src.data.preprocess.jepa import rolling_prior
from src.proj import CALENDAR, DB
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.data.data_module import DataModule
from src.res.model.runtime.data.module_data import ModuleData

__all__ = []


class JepaDataTest(TestCase):
    def module(
        self, stage: Literal['fit', 'predict', 'test', 'retrospective'] = 'fit', *, purge: int = 21,
        model: str = 'stock_jepa', variants: tuple[str, ...] = (), max_nan: float = 0.05,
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
            # A missing future close must remain missing in the teacher target.
            day[5, d0 + 125, 0, 1] = torch.nan
        else:
            y[:] = torch.nan
        rank = model == 'stock_jepa_rank'
        labels = ['std_lag1_10' if rank else 'std_lag1_5']
        data = ModuleData.initialize(['day'], labels, 'fit')
        data.blocks['day'] = DataBlock(day, stocks, dates, list(TRADE_FEAT))
        data.blocks['y'] = DataBlock(y, stocks, dates, labels)
        data.label_coverage = y.squeeze(2).isfinite()
        config = SimpleNamespace(
            module_type='nn', model_module=model, input_data_types=['day'], input_keys_all={'data': ['day']},
            input_final_types=[], input_data_prenorm={}, input_verify_x_max_nan_ratio=max_nan,
            input_verify_x_autofill={}, seq_steps={'day': 1}, seq_lens={'day': 41 if rank else 121}, labels=labels,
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

    def test_st_filter_before_label_normalization_only_during_fit(self):
        key = 'train.dataloader.exclude_st'
        module = self.module()
        module.config.Param[key] = True
        dates = module.y_date[module.step_idx.numpy()].tolist()

        def statuses(source, name, day, **kwargs):
            self.assertEqual((source, name), ('exposure', 'st'))
            self.assertIn(day, dates)
            self.assertFalse(kwargs['missing_ok'])
            return pd.DataFrame({'date': day, 'secid': [1, 5, 0],
                                 'st': pd.array([None, False, day == dates[0]], dtype='boolean')})

        with patch.object(DB, 'load', side_effect=statuses):
            module.setup_loader_static()
        train = module.train_dataloader()[0]
        self.assertNotIn(0, train.i[:, 0].tolist())
        self.assertIn(1, train.i[:, 0].tolist())
        self.assertTrue(module.y_std[0, module.step_idx[0]].isnan().all())
        self.assertIn(0, module.val_dataloader()[-1].i[:, 0].tolist())
        with patch.object(DB, 'load', side_effect=AssertionError('unexpected ST lookup')):
            self.module().setup_loader_static()
            for stage in ('predict', 'test', 'retrospective'):
                other = self.module(stage)
                other.config.Param[key] = True
                other.setup_loader_static()

    def test_st_filter_requires_matching_partition(self):
        module = self.module()
        module.config.Param['train.dataloader.exclude_st'] = True
        with patch.object(DB, 'load', side_effect=FileNotFoundError), self.assertRaises(FileNotFoundError):
            module.setup_loader_static()
        frame = pd.DataFrame({'date': [19990101], 'secid': [1], 'st': [False]})
        with patch.object(DB, 'load', return_value=frame), self.assertRaisesRegex(ValueError, 'exposure/st'):
            module.setup_loader_static()

    def test_rank_uses_short_history_and_only_training_gets_the_raw_target(self):
        module = self.module(model='stock_jepa_rank', purge=11)
        module.step_idx = torch.tensor([120, 121, 122, 132, 133, 134])
        raw = module.datas.x['day'].values[:, module.d0:, 0]
        raw[0, 100:102] = torch.nan
        raw[1, 100:103] = torch.nan
        raw[2, 80] = torch.nan
        module.setup_loader_static()
        train, = module.train_dataloader()
        rows = train.i[:, 0]
        self.assertEqual(set(range(68)) - set(rows.tolist()), {1, 2, 3})
        self.assertEqual(set(train.kwargs), {'jepa_future'})
        assert isinstance(train.x, torch.Tensor)
        self.assertEqual(train.x.shape, (65, 41, 6))
        self.assertTrue(train.x.isfinite().all())
        torch.testing.assert_close(train['jepa_future'], raw[rows, 121:132], equal_nan=True)
        self.assertTrue(all(not b.kwargs for b in module.val_dataloader()))
        for stage in ('predict', 'test', 'retrospective'):
            replay = self.module(stage, model='stock_jepa_rank')
            replay.setup_loader_static()
            batch = replay.loader_dict[stage][0]
            self.assertFalse(batch.kwargs)
            self.assertTrue(batch.y.isnan().all())
        overlap = self.module(model='stock_jepa_rank', purge=10)
        overlap.step_idx = module.step_idx
        with self.assertRaisesRegex(ValueError, 'validation boundary'):
            overlap.setup_loader_static()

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

    def test_internal_gaps_only_affect_encoder_input(self):
        module = self.module()
        day = module.datas.x['day'].values[:, module.d0:, 0]
        day[0, 100:106] = torch.nan  # Six days fit the 5% allowance.
        day[1, 40:47] = torch.nan
        day[2, 120] = torch.nan
        day[4, 0] = torch.nan
        day[6, 120, 5] = 0
        day[7, 110, 0] = torch.nan  # Partial bars cannot be treated as absent sessions.
        day[8, 60, 1] = 0
        day[9, 61, 5] = -1
        day[10, 62] = torch.nan
        day[10, 62, 0] = torch.inf
        day[0, 125] = torch.nan
        original = day.clone()
        module.setup_loader_static()
        batch = module.train_dataloader()[0]
        rows = batch.i[:, 0]
        self.assertEqual(set(range(68)) - set(rows.tolist()), {1, 2, 3, 4, 6, 7, 8, 9, 10})
        assert isinstance(batch.x, torch.Tensor)
        self.assertTrue(batch.x.isfinite().all())
        torch.testing.assert_close(batch.x[0, 100:106, :5], original[0, 99, 1].expand(6, 5))
        self.assertTrue(batch.x[0, 100:106, 5].eq(0).all())
        torch.testing.assert_close(batch.x[0, 106], original[0, 106])
        torch.testing.assert_close(day, original, equal_nan=True)
        torch.testing.assert_close(batch['jepa_prior'], rolling_prior(original[:, :121])[rows])
        self.assertTrue(batch['jepa_future'][0, 4].isnan().all())

    def test_prediction_endpoints_use_raw_bars_even_with_longer_replay(self):
        module = self.module('retrospective')
        day = module.datas.x['day'].values
        module.d0 = 0
        module.step_idx = torch.tensor([124])
        day[0, 4] = torch.nan
        day[1, 124] = torch.nan
        day[2, 68] = torch.nan
        module.setup_loader_static()
        long = module.retrospective_dataloader()[0]
        module.d0 = 4
        module.step_idx = torch.tensor([120])
        module.setup_loader_static()
        short = module.retrospective_dataloader()[0]
        self.assertEqual(short.i[:, 0].tolist(), list(range(2, 68)))
        torch.testing.assert_close(long.i[:, 0], short.i[:, 0])
        torch.testing.assert_close(long.x, short.x)
        torch.testing.assert_close(long['jepa_prior'], short['jepa_prior'])

    def test_strict_saved_config_and_market_wide_holes(self):
        strict = self.module('predict', max_nan=0.)
        strict.datas.x['day'].values[0, 50] = torch.nan
        strict.setup_loader_static()
        self.assertEqual(len(strict.loader_dict['predict'][0]), 67)
        missing = self.module('predict')
        missing.datas.x['day'].values[:, 50] = torch.nan
        missing.setup_loader_static()
        self.assertEqual(len(missing.loader_dict['predict']), 0)

    def test_small_batch_log_counts_stocks(self):
        module = self.module('predict')
        module.datas.x['day'].values[2:, -1] = torch.nan
        with patch.object(module.logger, 'error') as log:
            module.setup_loader_static()
        log.assert_called_once_with(f'batch_input of date {module.y_date[-1]} is too small: 2 stocks')
        self.assertEqual(len(module.loader_dict['predict']), 0)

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
