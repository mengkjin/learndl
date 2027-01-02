"""Independent small fixtures for BSE historical quote source checks."""
from __future__ import annotations

from io import BytesIO
from unittest import TestCase

import numpy as np
import pandas as pd

from diagnostics.history_202701.history_bse_sources import _classify, _day, _read

__all__ = []


class SourceTests(TestCase):
    def test_raw_identity_and_duplicate_controls(self):
        row = b'{"p":"day","d":20211116,"rows":[{"secid":834765},{"secid":833994}]}\n'
        frame = _read(BytesIO(row), {'834765': 920765})['day', 20211116]
        self.assertEqual(list(frame.index), [833994, 920765])
        with self.assertRaisesRegex(ValueError, 'Duplicate partition'):
            _read(BytesIO(row + row), {})
        with self.assertRaisesRegex(ValueError, 'Duplicate keys'):
            _read(BytesIO(row), {'834765': 920765, '833994': 920765})

    def test_limit_midpoint_is_a_check_only(self):
        quotes = pd.DataFrame([dict(open=10., low=9., high=11., close=10., preclose=10., volume=1.,
                                    amount=10., vwap=10., status=1, adjfactor=1.)], index=[1])
        values = pd.DataFrame([dict(close=10., float_share=100000., turnover_rate=1., total_share=200000.,
                                    total_mv=2000000.)], index=[1])
        limits = pd.DataFrame(dict(secid=[1, 2], up_limit=[13., 26.], down_limit=[7., 14.]), index=[1, 2])
        frame = _day(16, limits.index, quotes, values, limits)
        self.assertTrue(pd.isna(frame.loc[2, 'd16_close']))
        self.assertEqual(frame.loc[2, 'd16_mid'], 20.)
        with self.assertRaisesRegex(ValueError, 'midpoint'):
            _day(16, limits.index, quotes.assign(preclose=10.01), values, limits)
        with self.assertRaisesRegex(ValueError, 'amount'):
            _day(16, limits.index, quotes.assign(amount=11.), values, limits)
        with self.assertRaisesRegex(ValueError, 'turnover'):
            _day(16, limits.index, quotes, values.assign(float_share=10.), limits)
        with self.assertRaisesRegex(ValueError, 'roster'):
            _day(16, limits.index, quotes, values.iloc[:0], limits)

    def test_no_threshold_and_mixed_versions(self):
        frame = pd.DataFrame(dict(d16_close=[21.22, 10., 9., np.nan, np.nan],
                                  d17_preclose=[21.24, 10.1, 9., 5., np.nan],
                                  d17_close=[21., 10., 9., 4., np.nan],
                                  d16_volume=1., d16_amount=10., d16_float_share=100000.))
        fresh = pd.DataFrame(dict(close=[10.1], vol=[20.]), index=[1])
        report = _classify(frame, fresh)
        self.assertEqual(report.category.tolist(), ['additional_break', 'verified_close_break', 'check_volume',
                                                    'check_missing', 'unresolved_transfer'])
        self.assertEqual(report.loc[1, 'direct_volume_delta'], 1000.)
        self.assertEqual(report.loc[1, 'hybrid_vwap'], 5.)
        self.assertEqual(report.loc[1, 'hybrid_turnover_pct'], 2.)
        with self.assertRaisesRegex(ValueError, 'keys'):
            _classify(frame, pd.concat([fresh, fresh]))
        with self.assertRaisesRegex(ValueError, 'close'):
            _classify(frame, fresh.assign(close=10.))
