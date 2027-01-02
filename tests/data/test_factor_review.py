"""Test on-demand long factor comparisons without Tushare traffic or production writes."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.download.tushare import factor_review as review
from src.data.util.prices import quality

__all__ = []


def quotes() -> pd.DataFrame:
    return pd.DataFrame(dict(original=[79.35, 79.35, 72.136], close=[6.65, 6.85, 6.77],
                             preclose=[6.55, 6.65, 6.85], pctchange=[1.5267, 3.0075, -1.1679]),
                        index=[20261104, 20261105, 20261106])


def finding() -> quality.Finding:
    return quality.Finding(secid=600610, raw=600610, reason='factor_discontinuity',
                           previous_date=20261105, previous_factor=79.35, factor=72.136,
                           last_close=6.85, preclose=6.85, residual=-.09, implementation_date=None,
                           return_check=quality._ReturnCheck(signal='factor_discontinuity', projected_return=-.10153,
                                             published_return=-.10153, reported_return=-.011679,
                                             reference_return=-.011679, close=6.77, up_limit=7.54,
                                             down_limit=6.17, outside_limits=[], deviation_pp=-8.985))


class HistoryReviewTest(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.root = root / 'adjfactor_governance/factor_history'
        self.enterContext(patch.object(review.PATH, 'rslt_custom', root))
        self.enterContext(patch.object(review.MACHINE, 'platform_server', True))
        self.enterContext(patch.object(review.time, 'sleep'))
        self.enterContext(patch.object(review.DB, 'save', side_effect=AssertionError))
        self.warn = self.enterContext(patch.object(review.Logger, 'warning'))
        self.ts = self.enterContext(patch.object(review, 'TS'))
        self.ts.api.adj_factor.return_value = pd.DataFrame(dict(
            ts_code='600610.SH', trade_date=['20261106', '20261105', '20261104'], adj_factor=72.136))

    def test_old_revision_explains_jump_and_identifies_changed_archive(self):
        q = quotes()
        _, report = review._compare(q, pd.Series(72.136, index=q.index), q.original.iloc[:2])
        self.assertEqual(report['pattern'], 'historical')
        self.assertFalse(report['latest_changed'])
        self.assertEqual(report['archive_changes'], 2)
        self.assertAlmostEqual(report['fresh_gap_pp'], 0., places=4)
        self.assertLess(report['only_last_gap_pp'], -8.)
        self.assertEqual(report['return_changes'], 1)
        self.assertEqual(report['new_deviations'], 0)
        pd.testing.assert_frame_equal(q, quotes())

    def test_whole_version_can_move_a_break_to_an_earlier_day(self):
        q = pd.DataFrame(dict(original=[1., 2., 1.], close=[10., 5., 5.], pctchange=0.),
                         index=[20230101, 20230102, 20230103])
        _, report = review._compare(q, pd.Series(1., index=q.index), None)
        self.assertEqual(report['new_deviations'], 1)
        self.assertEqual(report['return_changes'], 2)
        self.assertEqual(report['historical_rows'], 1)
        _, report = review._compare(q, q.original.iloc[1:], None)
        self.assertEqual(report['pattern'], 'incomplete')
        _, report = review._compare(q, pd.Series([1., 2., 2.], index=q.index), None)
        self.assertEqual(report['pattern'], 'latest_only')

    def test_silent_below_threshold_and_no_listing_or_halt_expansion(self):
        row = finding()
        check = row.get('return_check')
        assert check is not None
        check.update(projected_return=.001, reported_return=0., published_return=.001)
        review.review_history(20261106, {20261106: [row]})
        check.update(published_return=.002)
        self.assertTrue(review._trigger(row))
        del row['return_check']
        review.review_history(20261106, {20261106: [row]})
        self.assertFalse(self.root.exists())
        self.warn.assert_not_called()
        self.ts.api.adj_factor.assert_not_called()

    def test_persisted_dedup_and_archive_tamper(self):
        prev = review._archive(self.root / 'archives/600610.SH/20200101', 20261105, quotes().original.iloc[:2])
        with (patch.object(review, '_listing', return_value=20200101),
              patch.object(review, '_quotes', return_value=quotes())):
            for _ in range(2):
                review.review_history(20261106, {20261106: [finding()]})
        self.ts.api.adj_factor.assert_called_once()
        out = self.root / 'reviews/20261106/600610.SH'
        report = json.loads((out / 'summary.json').read_text())
        self.assertEqual(report['alert'], finding())
        self.assertEqual(report['archive_changes'], 2)
        self.assertEqual(report['previous'], prev.name)
        self.assertTrue((out / 'comparison.csv').is_file())
        prev.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed comparison'):
            review._prior(prev.parent, 20261106)

    def test_rate_limit_and_resume_without_requerying_completed_windows(self):
        self.assertEqual(list(review._windows(19970101, 20270105)),
                         [(20130101, 20270105), (19980101, 20121231), (19970101, 19971231)])
        with patch.object(review, '_LIMIT', 1):
            with self.assertRaises(review._Deferred):
                review._fetch(self.root, self.root / 'tmp', '600610.SH', 20000101, 20261106)
            with self.assertRaises(review._Deferred):
                review._fetch(self.root, self.root / 'tmp', '600610.SH', 20000101, 20261106)
            self.ts.api.adj_factor.assert_called_once()
        part, = (self.root / 'tmp').glob('*.json')
        saved = json.loads(part.read_text())
        saved['data'] += 'changed'
        part.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, 'Changed factor'):
            review._fetch(self.root, part.parent, '600610.SH', 20000101, 20261106)

    def test_duplicate_wrong_code_and_invalid_factor_fail_closed(self):
        f = self.ts.api.adj_factor.return_value
        for altered in [pd.concat([f, f]), f.assign(ts_code='600611.SH'), f.assign(adj_factor=np.inf),
                        f.assign(adj_factor=0), f.iloc[:0], f.assign(trade_date='20270102')]:
            with self.assertRaises(ValueError):
                review._validated(altered, '600610.SH', 20261104, 20261106)

    def test_failure_is_local_to_the_diagnostic(self):
        handler = Mock(side_effect=OSError('unavailable'))
        with (patch.object(quality.DB, 'path') as path,
              patch.object(quality, 'inspect_date', return_value=[finding()])):
            path.return_value.is_file.return_value = True
            with quality.daily_review(20261106, review_history=handler):
                quality.quote_published(20261106)
        handler.assert_called_once()
        self.warn.assert_called_once()
        self.assertNotIn('unavailable)', self.warn.call_args.args[0])
