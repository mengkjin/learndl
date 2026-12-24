"""Verify the period count and disclosure protections of enhanced EP."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data
from src.res.factor.defs.stock.level1.fundamental import valuation_augment

__all__ = ['EPAugmentHistoryTest']


class EPAugmentHistoryTest(unittest.TestCase):
    def test_at_least_four_usable_periods_and_all_observed_thresholds(self):
        quarters = [20230331, 20230630, 20230930, 20231231, 20240331, 20240630, 20240930, 20241231, 20250331]
        index = pd.MultiIndex.from_product([range(1, 7), quarters], names=['secid', 'end_date'])
        frame = pd.DataFrame({'dedt': 10., 'npro': 10., 'total_np': 10., 'sales': 5e8}, index=index)
        # Four complete periods, three complete periods, and a partial loss.
        frame.loc[(1, quarters[4:]), :] = np.nan
        frame.loc[(2, quarters[3:]), :] = np.nan
        frame.loc[(3, 20230331), ['npro', 'sales']] = [-5., np.nan]
        # Enough values per field but fewer than four jointly complete periods.
        frame.loc[(4, quarters[:4]), 'dedt'] = np.nan
        frame.loc[(4, quarters[4:8]), 'sales'] = np.nan
        frame.loc[(5, 20240630), 'sales'] = np.nan

        def history(expr, day, length):
            self.assertEqual(length, 9)
            key = expr.split('@')[0]
            result = frame[[key]].copy()
            if key == 'sales':
                result.attrs[financial_data._DISCLOSURE_BLOCKED] = frozenset({(5, 20240630)})
            return result

        with patch.object(valuation_augment.DATAVENDOR, 'get_fin_hist', side_effect=history):
            actual = valuation_augment.etop_augment_range(20250630)
        self.assertEqual(actual.to_dict(), {1: True, 2: False, 3: False, 4: False, 5: False, 6: True})

    def test_original_replay_retains_prior_short_history_behavior(self):
        index = pd.MultiIndex.from_tuples([(1, 20241231), (1, 20250331)], names=['secid', 'end_date'])
        frame = pd.DataFrame({'value': [5e8, 5e8]}, index=index)
        with patch.object(valuation_augment.DATAVENDOR, 'get_fin_hist', return_value=frame):
            self.assertFalse(valuation_augment.etop_augment_range(20250630).at[1])
            with financial_data.strict_financial_history():
                self.assertTrue(valuation_augment.etop_augment_range(20250630).at[1])
