"""Isolated checks for adjustment evidence classification, source identity and quote boundaries."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from diagnostics.history_202701.history_overlap_review import _basis, _check_live, _compare_quotes, _unique, _verified

__all__ = []


class ReviewTests(TestCase):
    def test_equal_rebased_and_precision_are_distinct(self):
        self.assertEqual(_basis('M', 1., 1., 1.0044, 1.0044), 'same_target')
        self.assertEqual(_basis('B1', 2., 1., 2.01, 1.005), 'same_ratio_new_basis')
        self.assertEqual(_basis('A3', 4.844, 4.8443, 4.844, 4.8443), 'same_ratio_new_basis')
        self.assertEqual(_basis('B2', 4.612, 4.6123, 5.3035, 5.3039), 'different_basis_near_ratio')
        self.assertEqual(_basis('B2', np.nan, 4., 2., 5.), 'check_missing_anchor')
        self.assertEqual(_basis('B2', 1., 1., 2., 5.), 'check_ratio')

    def test_live_digest_includes_market_fields_and_raw_identity(self):
        row = pd.Series(dict(secid=430300, published=1.005, close=9., preclose=10., status=1))
        live = row.rename(index={'published': 'adjfactor'})
        first = _check_live(row, live, 920300, 20230519)
        self.assertNotEqual(first, _check_live(row, live, 920300, 20230520))
        for field in ('close', 'adjfactor', 'status', 'preclose'):
            changed = live.copy()
            changed[field] += .0001
            with self.assertRaisesRegex(ValueError, 'drift'):
                _check_live(row, changed, 920300, 20230519)

    def test_frozen_input_hash_and_duplicates(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'evidence'
            path.write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'drift'):
                _verified(path, 'x')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            _unique(pd.DataFrame(dict(sid=[1, 1], day=20211116)), ['sid', 'day'])

    @staticmethod
    def sample() -> pd.DataFrame:
        return pd.DataFrame(dict(sid=[2, 1, 1], day=[1, 1, 2], vol=[9., 10., 12.], volume=[np.nan, 1., .9],
                                 close=[9., 10., 11.], pre_close=[10., 10., 10.], pct_chg=[-10., 0., 10.],
                                 stored_close=[np.nan, 10., 10.98]))

    def test_volume_units_and_adjacent_prices_by_security(self):
        data = _compare_quotes(self.sample())
        self.assertEqual(list(data.category), ['boundary', 'different_close', 'absent_day'])
        self.assertEqual(data.loc[2, 'volume_delta_shares'], 300.)
        self.assertAlmostEqual(data.close_return_delta_bp.iloc[1], 20.)
        self.assertTrue(np.isnan(data.old_chain_gap_bp.iloc[2]))

    def test_broken_refreshed_chain_fails_closed(self):
        for col in ('vol', 'pre_close', 'pct_chg'):
            data = self.sample()
            data.loc[2, col] = 0
            with self.assertRaises(ValueError):
                _compare_quotes(data)
