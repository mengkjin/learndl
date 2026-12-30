"""Regression coverage for historical universe membership and its migration."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from src.data import DATAVENDOR
from src.res.universe import universe as univ

__all__ = []


class UniverseListingTest(unittest.TestCase):
    def test_filter_before_top_cutoff(self):
        date = 20200601
        desc = pd.DataFrame(index=[2, 3])
        values = pd.DataFrame({'circ_mv': [100, 50, 10], 'secid': [920344, 2, 3]})
        with (patch.object(DATAVENDOR.INFO, 'get_desc', return_value=desc) as get_desc,
              patch.object(DATAVENDOR.TRADE, 'closest_date', return_value=date),
              patch.object(DATAVENDOR.TRADE, 'get_val', return_value=values),
              patch.object(univ.UniverseExclusions, 'append_exclusions', side_effect=lambda df, d, *, write_cache: df),
              patch.object(univ.Save, 'df'), patch.object(univ.DB, 'path')):
            for name, expected in [('all', [2, 3]), ('top1', [2])]:
                actual = univ.UniverseMembers(name).get_universe_df(date, rebuild=True)
                self.assertEqual(actual.secid.tolist(), expected)
                get_desc.assert_called_with(date)
