"""Exercise frozen quote validation, unit conversions and cross-table conflicts offline."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from diagnostics.history_202701.history_bse_vendor import _compare, _convert, _extract, _review, _turnover, _validate

__all__ = []


class VendorTest(TestCase):
    def test_frozen_keys_and_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'daily' / '920198.BJ.csv'
            path.parent.mkdir()
            path.write_text('ts_code,trade_date\n920198.BJ,20211115\n')
            meta = dict(sha=sha256(path.read_bytes()).hexdigest(), count=1, key='daily', symbol='920198.BJ')
            path.with_suffix('.json').write_text(json.dumps(meta))
            self.assertEqual(len(_extract(root, 'daily', '920198.BJ', [20211115])[0]), 1)
            with self.assertRaisesRegex(ValueError, 'keys'):
                _extract(root, 'daily', '920198.BJ', [20211116])
            path.write_bytes(b'drift')
            with self.assertRaisesRegex(ValueError, 'Changed'):
                _extract(root, 'daily', '920198.BJ', [20211115])

    def test_existing_loader_and_unchanged_vendor_turnover(self):
        key = dict(ts_code='920198.BJ', trade_date=20211116)
        data = dict(
            daily=pd.DataFrame([dict(**key, open=10., low=9., high=11., close=10., pre_close=10.,
                                     vol=30., amount=30., pct_chg=0.)]),
            daily_basic=pd.DataFrame([dict(**key, close=10., total_share=100., float_share=50., free_share=25.,
                                           total_mv=1000., circ_mv=500., turnover_rate=.4, turnover_rate_f=.8)]),
            adj_factor=pd.DataFrame([dict(**key, adj_factor=1.)]),
            stk_limit=pd.DataFrame([dict(**key, up_limit=13., down_limit=7.)]),
            suspend_d=pd.DataFrame([dict(**key, suspend_type='R')]))
        q, v = _convert(data, 20211116)
        self.assertEqual(q.index.tolist(), [920198])
        self.assertEqual(q.volume.item(), 3.)
        self.assertEqual(v.total_mv.item(), 10_000_000.)
        self.assertEqual(q.status.item(), 1.)
        _validate(q, v, q)
        reviews = _turnover(q, v, v, 20211116)
        self.assertEqual(reviews.mismatch.tolist(), [True, True])
        self.assertEqual(reviews.proposed.tolist(), [.6, 1.2])
        self.assertEqual(v.turnover_rate.item(), .4)
        with self.assertRaisesRegex(ValueError, 'vwap'):
            _validate(q.assign(vwap=8.), v, q)
        with self.assertRaisesRegex(ValueError, 'limits'):
            _convert({**data, 'stk_limit': data['stk_limit'].iloc[:0]}, 20211116)

    def test_review_never_silently_accepts_a_mixed_version(self):
        grid = pd.DataFrame([dict(date=20211116, secid=920305, physical=835305, table='day', action='review',
                                  change_close=True, old_close=21.22, new_close=21.24,
                                  change_adjfactor=True, old_adjfactor=3.2584, new_adjfactor=1.)])
        turnover = pd.DataFrame([dict(date=20211116, secid=920305, field='turnover_rate', previous=1.,
                                     vendor=1., proposed=1.1, mismatch=True)])
        review = _review(grid, turnover)
        self.assertFalse(review.approved.any())
        self.assertEqual(set(review.review), {'retain_factor_basis', 'review_revised_quote',
                                             'review_volume_based_turnover'})
        self.assertTrue(review.physical.eq(835305).all())
        with self.assertRaisesRegex(ValueError, 'keys'):
            _review(pd.concat([grid, grid]), turnover)

    def test_physical_identity_and_non_overlapping_keys(self):
        old = pd.DataFrame(dict(secid=[430198, 833994], close=[11., 10.]), index=[920198, 833994])
        new = pd.DataFrame(dict(close=[10., 8.]), index=[920198, 920433])
        frame = _compare(old, new, 20211116, 'day').set_index('secid')
        self.assertEqual(frame.loc[920198, 'physical'], 430198)
        self.assertEqual(frame.action.to_dict(), {920198: 'review', 833994: 'old_only', 920433: 'missing'})
