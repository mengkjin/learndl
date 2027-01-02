"""Isolated fixtures for residual audit timing, data masks and rank comparisons."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from diagnostics.history_202701 import history_residual_audit as audit

__all__ = []


class ResidualAuditTest(unittest.TestCase):
    def test_empty_partial_zero_new_keys_and_inception(self):
        panel = pd.DataFrame({
            1: [.1, .02, -.02], 2: [-.3, .01, np.nan], 3: [.2, np.nan, np.nan],
            4: [np.nan, 0, -.06], 5: [np.nan] * 3, 6: [1., 1., 1.]}, index=[10, 11, 12])
        prices = pd.Series(.01, index=[1, 2, 3, 4, 5, 7])
        ref = audit._reference(panel, [10, 11, 12], prices)
        np.testing.assert_allclose(ref.old, [.1, -.29, .2, -.06, np.nan, np.nan])
        np.testing.assert_allclose(ref.partial, [0, .01, np.nan, -.06, np.nan, np.nan])
        np.testing.assert_allclose(ref.strict, [0, np.nan, np.nan, -.06, np.nan, np.nan])
        self.assertTrue(ref.index.equals(prices.index))

    def test_invalid_residual_window(self):
        price = pd.Series([1.])
        panel = pd.DataFrame([.1, np.nan, .2])
        for broken in [panel.iloc[[0, 2]], panel.iloc[[0, 0, 2]], panel.iloc[::-1],
                       pd.concat([panel, panel], axis=1), panel.fillna(np.inf)]:
            with self.assertRaises(ValueError):
                audit._reference(broken, [0, 1, 2], price)

    def test_mask_ipo_plus_21_and_delisted_at_endpoint(self):
        desc = pd.DataFrame(dict(secid=[1, 2, 3], exchange_name=['BSE', 'SZSE', 'SSE'],
                                 list_dt=[20231130] * 3, delist_dt=[99991231, 20240103, 99991231]))
        dates = [20240102, 20240103]
        panel = pd.DataFrame(0., index=dates, columns=[1, 2, 3, 4])
        with patch.object(audit.CALENDAR, 'offset', return_value=np.array([20240103, 20240102])) as offset:
            masked = audit._mask(panel, desc)
        self.assertEqual(offset.call_args.args[1:], (21, 'td'))
        np.testing.assert_equal(masked.to_numpy(), np.array([
            [np.nan, np.nan, 0., np.nan], [0., np.nan, 0., np.nan]]))

    def test_rank_on_common_finite_names(self):
        a = pd.Series(range(11), dtype=float)
        b = -a.iloc[:10]
        result = audit._compare(a, b)
        self.assertEqual(result['common'], 10)
        self.assertEqual(result['changed'], 9)
        self.assertAlmostEqual(result['rank_corr'], -1)
        self.assertEqual(result['top_exits'], 1)
