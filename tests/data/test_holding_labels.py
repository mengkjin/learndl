"""Check the opt-in holding window, its security axis and training-time missingness."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from src.data.util import residual_labels
from src.data.util.residual_labels import ResidualPolicy
from src.proj import CALENDAR
from src.res.derived import labels
from src.res.model.data.operations import DataOperator

__all__ = []


class HoldingLabelsTest(TestCase):
    def setUp(self):
        self.day = 20241230
        self.dates = list(map(int, CALENDAR.range(self.day, 20250214, 'td')))
        raw = pd.DataFrame({'ret': [.25, np.nan, .15, -.2, 0.]}, index=pd.Index([1, 2, 3, 4, 5], name='secid'))
        self.price = self.enterContext(patch.object(labels, 'get_period_ret', return_value=raw))
        self.exret = self.enterContext(patch.object(labels.RISK, 'get_exret'))
        self.end = self.enterContext(patch.object(labels.RISK, 'get_res', return_value=pd.DataFrame({'secid': [1]})))

    @staticmethod
    def _data(dates: list[int]) -> pd.DataFrame:
        keys = pd.MultiIndex.from_product([dates, [1, 2, 3, 4]], names=['date', 'secid'])
        frame = pd.DataFrame({'resid': [.01, 0., np.nan, -.02] * len(dates)}, index=keys)
        frame.loc[(dates[1], 4), 'resid'] = np.nan
        frame.loc[(dates[-1], 1), 'resid'] = -.04
        return frame

    def test_complete_window_keeps_price_keys_and_true_zero(self):
        for lag in (0, 1):
            for days in (5, 10, 20):
                sessions = self.dates[lag+1:lag+1+days]
                data = self._data(sessions)
                self.exret.return_value = data.drop(index=[(sessions[2], 4)])
                result = labels.ClassicLabelsUpdater.calculate(self.day, days, bool(lag), residual_policy=ResidualPolicy.HOLDING)
                assert result is not None
                self.exret.assert_called_with(sessions[0], sessions[-1], mask=True, pivot=False)
                self.price.assert_called_with(self.dates[lag], sessions[-1], 'close')
                self.assertEqual(list(result.secid), [1, 2, 3, 4, 5])
                np.testing.assert_allclose(result[f'res_lag{lag}_{days}'],
                                           [days * .01 - .05, 0, np.nan, np.nan, np.nan], atol=1e-14)
                np.testing.assert_allclose(result[f'rtn_lag{lag}_{days}'], [.25, np.nan, .15, -.2, 0.])
        self.end.assert_not_called()

    def test_invalid_sessions_keys_or_infinity_fail_closed(self):
        data = self._data(self.dates[1:6])
        for bad in (data.iloc[4:], self._data(self.dates[:5]), pd.concat([data, data.iloc[:1]]),
                    data.replace(.01, np.inf), data.rename(index={2: np.nan}, level='secid')):
            self.exret.return_value = bad
            with self.assertRaisesRegex(ValueError, 'residual'):
                labels.calc_classic_labels(self.day, 5, False, residual_policy=ResidualPolicy.HOLDING)

    def test_active_daily_policy_still_includes_first_day(self):
        self.exret.return_value = pd.DataFrame({1: [.01]*6}).rename_axis(columns='secid')
        frame = labels.ClassicLabelsUpdater.calculate(self.day, 5, True)
        assert frame is not None
        self.exret.assert_called_once_with(self.dates[1], self.dates[6])
        self.assertAlmostEqual(frame.res_lag1_5.item(), .06)
        self.assertEqual(len(frame), 1)

    def test_model_does_not_restore_a_missing_strict_target(self):
        op = DataOperator(Mock(spec=[]))
        names = ['res_lag1_5', 'y_lag0@res_lag0_10', 'y@res_lag1_20', 'std_lag1_5']
        args = (torch.full((1, 1, 4), torch.nan), np.array([self.day]), np.array([1]), names)
        with patch.object(residual_labels, 'ACTIVE_RESIDUAL_POLICY', ResidualPolicy.HOLDING):
            filled = op.fill_y_zero_no_trade(*args)
            self.assertTrue(torch.isnan(filled[..., :3]).all())
            self.assertEqual(filled[..., 3].item(), 0)
        self.assertTrue(op.fill_y_zero_no_trade(*args).eq(0).all())
