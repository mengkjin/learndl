"""Regression checks for annual calibration, label independence and archived inference windows."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.data import DataBlock
from src.data.preprocess.core import TRADE_FEAT
from src.data.preprocess.jepa_ridge import ExpandingRidge, RidgeSnapshot
from src.proj import CALENDAR
from src.proj.util.functional.device import Device
from src.res.algo import AlgoModule
from src.res.algo.nn.model.stock_jepa_full import StockJEPAFull
from src.res.algo.nn.model.stock_jepa_v3 import StockJEPAV3
from src.res.model.core.batch import BatchOutput
from src.res.model.data.data_module import DataModule
from src.res.model.config.config import ModelConfig
from src.res.model.data.jepa import JEPAPanel
from src.res.model.data.module_data import ModuleData

__all__ = []


def _config(name='stock_jepa_full', **override) -> ModelConfig:
    cfg = ModelConfig(schedule_name=f'stock_jepa/{name}', stage=0, resume=0, selection=0,
                      short_test=False, training_mode='full', vb_level='never',
                      override={'env.mem_storage': True, 'train.dataloader.shuffle_option': 'static',
                                'model.window': 180, **override})
    cfg.device = Device(policy='cpu_only')
    return cfg


class FullPanelTest(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(83)
        self.dates = CALENDAR.range(20200101, 20240430, 'td')
        n, t = 66, len(self.dates)
        self.levels = (torch.randn(t) * .01).cumsum(0).exp()
        close = (torch.randn(n, t) * .018).cumsum(1).exp()
        self.day = torch.stack((close * .99, close, close * 1.02, close * .98, close * .997,
                                torch.rand(n, t) * 5), -1).unsqueeze(2)
        self.y = torch.randn(n - 1, t, 1, 1)
        self.node = int(self.dates[-20])
        self.enterContext(patch('src.res.model.data.jepa.load_benchmark',
                                side_effect=lambda dates: self.levels[np.searchsorted(self.dates, dates)]))

    def _module(self, start=0, stop=None, *, inference=False, name='stock_jepa_full'):
        days = slice(start, stop)
        dates = self.dates[days]
        cfg = _config(name)
        data = DataModule(cfg, use_data='fit', vb_level='never')
        blocks = {
            'day': DataBlock(self.day[:, days].clone(), np.arange(len(self.day)), dates, list(TRADE_FEAT)),
            'y': DataBlock(self.y[:, days].clone(), np.arange(len(self.y)), dates, cfg.labels),
        }
        if inference:
            blocks['y'].values.fill_(torch.nan)
        with (
            patch.object(ModuleData, 'target_start_end', return_value=(dates[0], dates[-1])),
            patch.object(ModuleData, 'load_preprocess_block', side_effect=lambda key, **kw: blocks[key]),
            patch.object(ModuleData, '_load_norms'),
            patch.object(data, 'set_critical_dates'),
        ):
            data.load_data()
        return data

    def test_st_filter_schedule_override(self):
        key = 'train.dataloader.exclude_st'
        self.assertFalse(_config().Param.get(key))
        self.assertTrue(_config('stock_jepa_full', **{key: True}).Param[key])

    def test_st_filter_shared_with_full_panel(self):
        data = self._module()
        param, = data.config.model_param

        def without_first(effective):
            keep = effective.clone()
            keep[0] = False
            return keep

        with patch.object(data, 'filter_st_samples', side_effect=without_first) as apply_filter:
            data.setup('fit', param, self.node)
        apply_filter.assert_called_once()
        for batch in (data.train_dataloader()[0], data.val_dataloader()[0]):
            self.assertNotIn(0, batch.i[:, 0].tolist())
            self.assertEqual(len(batch), len(self.day) - 1)

    def test_schedule_contract(self):
        for variant, revision in [('stock_jepa_full', True), ('stock_jepa_full_no_revision', False)]:
            cfg = _config(variant)
            self.assertIs(cfg.model_param[0]['use_revision'], revision)
            self.assertEqual(cfg.seq_lens, {'day': 189})
            self.assertEqual(cfg.labels, ['std_lag1_20'])
            self.assertEqual(cfg.trainer_scheduler['name'], 'step')
        for key, value, error in [('train.dataloader.purge_horizon', 20, 'future path'),
                                  ('train.phases', [{'name': 'readout', 'max_epochs': 3}], 'representation'),
                                  ('input.sequence.lens', {'day': 126}, '189')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                _config(**{key: value})

    def test_calibration_matches_one_fit_and_excludes_future(self):
        panel = self._module().jepa_panel
        first = int(np.searchsorted(self.dates, 20220101))
        second = int(np.searchsorted(self.dates, 20230101))
        early = panel.calibration(first)
        later = panel.calibration(second)
        ref = ExpandingRidge()
        ref.update(panel.asset[:, :second], panel.market[:second], panel.close[:, :second],
                   panel.ew_log[:second], panel.eligible[:, :second])
        self.assertEqual(ref.count, later.count)
        self.assertEqual(early.count, (first - 188 - 21) * len(self.day))
        torch.testing.assert_close(later.pack(), ref.snapshot().pack(), rtol=1e-6, atol=1e-7)
        self.day[:, first:, :, :5] *= 2
        self.levels[first:] *= 3
        changed = self._module().jepa_panel
        torch.testing.assert_close(early.pack(), changed.calibration(first).pack(), rtol=0, atol=0)
        self.assertFalse(torch.equal(later.pack(), changed.calibration(second).pack()))

    def test_lazy_batches_and_short_replay(self):
        data = self._module()
        param, = data.config.model_param
        data.setup('fit', param, self.node)
        first = data.train_dataloader()[0]
        last = data.train_dataloader()[-1]
        valid = data.val_dataloader()[0]
        final = data.val_dataloader()[-1]
        self.assertLess(int(CALENDAR.td(last.date0, 21)), valid.date0)
        self.assertLess(int(CALENDAR.td(final.date0, 21)), self.node)
        self.assertEqual(len(first), len(self.day))
        self.assertTrue(first.y[-1].isnan().all())
        self.assertTrue(first['jepa_valid'][-1])
        assert isinstance(first.x, torch.Tensor)
        self.assertEqual(first.x.shape, (len(self.day), 126, 40))
        self.assertEqual(first['jepa_future'].shape, (len(self.day), 21, 40))
        self.assertTrue(all(b.x.ndim == 2 and not b.kwargs for b in data.storage.memdisk.values()))
        panel = data.jepa_panel
        t = int(np.searchsorted(self.dates, first.date0))
        frozen = panel.calibration(int(np.searchsorted(self.dates, valid.date0)))
        annual = panel.calibration(int(np.searchsorted(self.dates, first.date0 // 10000 * 10000 + 101)))
        torch.testing.assert_close(first['jepa_reference'], frozen.pack().float())
        torch.testing.assert_close(first['jepa_prior'], annual.prior(panel.sequence(first.i[:, 0], t, t + 1)[:, 0]))
        torch.testing.assert_close(first['jepa_future'], annual.standardize(panel.sequence(first.i[:, 0], t + 1, t + 22)))
        net = AlgoModule.get_nn('stock_jepa_full', param)
        assert isinstance(net, StockJEPAFull)
        net.set_phase('representation')
        net.train()
        net(first)
        restored = AlgoModule.get_nn('stock_jepa_full', param, state_dict=net.state_dict())
        at = len(self.dates) - 1
        date = int(self.dates[at])
        short = self._module(at - 188, inference=True)
        with patch.object(JEPAPanel, 'calibration', side_effect=AssertionError('recomputed during inference')):
            for module in (data, short):
                module.setup('retrospective', param, self.node, retro_start_date=date, retro_end_date=date)
            replay = short.get_batch_input_of_date(date)
            assert isinstance(replay.x, torch.Tensor)
            self.assertEqual(replay.kwargs, {})
            self.assertTrue(replay.y.isnan().all())
            full = data.retrospective_dataloader()[0]
            torch.testing.assert_close(replay.x, full.x, equal_nan=True)
            with torch.no_grad():
                result = BatchOutput(restored(replay))
                self.assertTrue(result.pred.isfinite().all())
                torch.testing.assert_close(result.pred, BatchOutput(restored(full)).pred, rtol=1e-4, atol=1e-5)
                snapshot = RidgeSnapshot.unpack(first['jepa_reference'])
                explicit = restored(snapshot.standardize(replay.x), jepa_prior=snapshot.prior(replay.x[:, -1]))
                torch.testing.assert_close(result.pred, explicit[0])

    def test_v3_entry_alignment_and_archived_prediction(self):
        data = self._module(name='stock_jepa_v3')
        param, = data.config.model_param
        data.setup('fit', param, self.node)
        batch = data.train_dataloader()[0]
        t = int(np.searchsorted(self.dates, batch.date0))
        closes = self.day[batch.i[:, 0], t + 1:t + 22, 0, 1]
        torch.testing.assert_close(batch['jepa_path'][:, :, 0], closes.log().diff(dim=1))
        self.assertEqual(batch['jepa_valid'].shape, (len(self.day), 21))
        self.assertTrue(batch.y[-1].isnan().all())
        self.assertLess(int(CALENDAR.td(data.train_dataloader()[-1].date0, 21)), data.val_dataloader()[0].date0)
        self.assertLess(int(CALENDAR.td(data.val_dataloader()[-1].date0, 21)), self.node)
        net = AlgoModule.get_nn('stock_jepa_v3', param)
        assert isinstance(net, StockJEPAV3)
        net.set_phase('representation')
        net.train()
        net(batch)
        restored = AlgoModule.get_nn('stock_jepa_v3', param, state_dict=net.state_dict())
        short = self._module(len(self.dates) - 189, inference=True, name='stock_jepa_v3')
        date = int(self.dates[-1])
        with patch.object(JEPAPanel, 'calibration', side_effect=AssertionError('inference refit')):
            short.setup('retrospective', param, self.node, retro_start_date=date, retro_end_date=date)
            replay = short.get_batch_input_of_date(date)
            self.assertEqual(replay.kwargs, {})
            assert isinstance(replay.x, torch.Tensor)
            snap = RidgeSnapshot.unpack(batch['jepa_reference'])
            with torch.no_grad():
                explicit = restored(snap.standardize(replay.x), jepa_prior=snap.prior(replay.x[:, -1]))
                result = restored(replay)
                torch.testing.assert_close(result, explicit)
                self.assertTrue(result[0].isfinite().all())

    def test_observability_and_missing_market(self):
        self.day[0, -1, 0, 5] = 0
        self.day[1, -3, 0, 1] = torch.nan
        self.day[2, -90:-80, 0] = torch.nan
        panel = self._module().jepa_panel
        self.assertEqual(panel.eligible[:3, -1].tolist(), [False, True, False])
        self.assertFalse(panel.target_ok[1, -1])
        with self.assertRaisesRegex(ValueError, '189'):
            self._module(-188).jepa_panel
        self.levels[-3] = torch.nan
        data = self._module()
        date = int(self.dates[-1])
        with self.assertRaisesRegex(ValueError, 'CSI 300'):
            data.setup('retrospective', data.config.model_param[0], self.node, retro_start_date=date, retro_end_date=date)
