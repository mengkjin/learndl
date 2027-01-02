"""Stock supplement isolation and quiet incremental quote checks."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.util.prices import quality, supplement
from src.data.util.prices.closed_listing import ClosedListingBook
from src.proj import PATH

__all__ = ['SupplementTest', 'QualityTest']


def quotes(codes, factors, price=10.):
    return pd.DataFrame(dict(secid=codes, adjfactor=factors, close=price, preclose=price, status=1.))


class SupplementTest(unittest.TestCase):
    """Only the confirmed edition is a current input. Old cases belong to the manual audit."""

    def test_active_entries_are_standalone_and_date_gated(self):
        folder = PATH.resource / 'default_data/supplement/adjfactor'
        book = supplement.AdjfactorBook()
        data = json.loads((folder / 'records.json').read_bytes())
        day = data['effective_from']
        self.assertFalse(book.dates(asof=int((pd.Timestamp(str(day)) - pd.Timedelta(days=1)).strftime('%Y%m%d'))))
        self.assertFalse((folder / 'equity_history.json').exists())
        self.assertEqual({case['status'] for case in data['cases']}, {'confirmed'})
        self.assertTrue(all('ranges_from' not in case for case in data['cases']))
        latest = max([day, *[case['decision']['approved_from'] for case in data['cases']]])
        for date in book.dates(asof=latest):
            entries = book.select(date, asof=latest)
            self.assertEqual(entries, book.select(date, asof=latest, preview=True))
            for sid, item in entries.items():
                raw = quotes([item.raw], [item.value])
                result = book.read(date, asof=latest, reader=lambda _: raw)
                self.assertEqual(result.issues, {sid: 'vendor_converged'})
                self.assertFalse(result.applied)
        if data['cases']:
            data['cases'][0]['status'] = 'withdrawn'
            with self.assertRaisesRegex(ValueError, 'standalone'):
                supplement.AdjfactorBook(content=json.dumps(data).encode())

    def test_closed_listing_controls_never_extend_to_successor(self):
        book = ClosedListingBook()
        data = json.loads((PATH.resource / 'default_data/supplement/adjfactor/closed_listing.json').read_bytes())
        asof = book.latest_review
        days = book.coverage(asof=asof)
        self.assertEqual(book.dates(asof=asof), tuple(e['day'] for e in data['events']))
        self.assertEqual(days, tuple(sorted(set(days))))
        self.assertEqual(days[-1], data['last']['date'])
        self.assertFalse(book.in_window(data['delist_dt']))
        self.assertFalse(book.in_window(20061026))
        listing = pd.DataFrame(dict(secid=[600018, 600018], list_dt=[20000719, 20061026],
                                    delist_dt=[20061020, 99991231]))
        book.check_listing(listing)
        with self.assertRaisesRegex(ValueError, 'listing boundary'):
            book.check_listing(listing.iloc[:1])
        with self.assertRaisesRegex(ValueError, 'source_changed'):
            book.check_carry(days[0], quotes([600018], [1.]))


class QualityTest(unittest.TestCase):
    def test_recovery_links_to_prior_alert_without_backdating_or_changing_quotes(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        prior = quotes([1, 2], [5., 1.]).assign(date=20251030)
        broken = quotes([1, 2], [1., 1.])
        broken.loc[1, 'preclose'] = 9.95
        initial = quality.detect(broken, prior, {2: 20251021})
        with patch.object(quality.Logger, 'warning'):
            quality._report(20251031, initial, root)
        self.assertFalse(quality._history(root, 20251031))
        clean = quotes([1, 2], [5., 10 / 9.95])
        before = clean.copy()
        rows = quality.detect(clean, broken.assign(date=20251031), {}, history=quality._history(root, 20251103))
        self.assertEqual([(r['reason'], r['related_date']) for r in rows if 'related_date' in r],
                         [('possible_recovery', 20251031), ('possible_catchup', 20251031)])
        pd.testing.assert_frame_equal(clean, before)

    def test_only_visible_implementation_not_proposal_or_future(self):
        dividends = pd.DataFrame(dict(
            secid=[1, 2, 3, 4, 5], div_proc=['实施', '预案', '实施', '实施', '实施'],
            ex_date=['20250217']*4 + ['20250218'],
            imp_ann_date=['20250214', '20250214', '20250217', '20250218', '20250214']))
        with (patch.object(quality.DB, 'dates', return_value=[20241231]),
              patch.object(quality.DB, 'load', return_value=dividends)):
            self.assertEqual(quality._implemented(20250217), {1: 20250214})

    def test_missing_dividend_data_still_checks_quotes(self):
        with (patch.object(quality, 'read_quotes', return_value=quotes([1], [1.])),
              patch.object(quality, '_previous', return_value=quotes([1], [2.]).assign(date=20250214)),
              patch.object(quality, '_implemented', side_effect=OSError('unavailable')),
              patch.object(quality, '_report') as report, patch.object(quality.Logger, 'warning') as warn):
            quality.inspect_date(20250217)
            self.assertIn('incomplete', warn.call_args.args[0])
            self.assertEqual(report.call_args.args[1][0]['reason'], 'reset_to_one')

    def test_clean_action_silent_and_invalid_source_detected(self):
        cur = quotes([1, 2, 3, 4, 5], [2., 1., np.nan, 0., 1.])
        cur.loc[[0, 4], 'preclose'] = 5.
        prev = quotes([1, 2, 3, 4, 5], [1., 2., 1., 1., 1.]).assign(date=20250214)
        rows = quality.detect(cur, prev, {1: 20250201, 3: 20250201, 5: 20250201})
        self.assertEqual({r['secid']: r['reason'] for r in rows}, {
            2: 'reset_to_one', 3: 'missing_on_action', 4: 'invalid', 5: 'delayed_adjustment'})
        self.assertFalse(quality.detect(cur.iloc[:1], prev, {1: 20250201}))

    def test_cluster_local_and_does_not_expand_market_rounding(self):
        current = quotes(range(920001, 920101), [1.2]*10 + [1.0001]*90)
        prev = quotes(range(920001, 920101), [1.]*100).assign(date=20251030)
        self.assertEqual(len(quality.detect(current, prev, {})), 10)
        self.assertEqual(len(quality.detect(current.iloc[:25], prev, {})), 25)

    def test_resumption_uses_prior_quote_and_respects_listing(self):
        current = quotes([302132, 2], [1., 1.])
        desc = pd.DataFrame({'secid': [302132, 2], 'list_dt': [20080101, 20250218]})
        with (patch.object(quality.DB, 'load', return_value=desc),
              patch.object(quality.CALENDAR, 'trailing', return_value=np.array([20250214, 20250217, 20250218])),
              patch.object(quality, 'read_quotes', side_effect=[quotes([3], [1.]), quotes([300114, 2], [5.976, 2.])])):
            prev = quality._previous(20250218, current)
        result = quality.detect(current, prev, {})
        self.assertEqual([(r['secid'], r['previous_date']) for r in result], [(302132, 20250214)])

    def test_daily_only_once_and_outside_quiet(self):
        with (patch.object(quality, 'inspect_date') as inspect,
              patch.object(quality.DB, 'path') as path):
            path.return_value.is_file.return_value = True
            with quality.daily_review(None):
                quality.quote_published(20250214)
            inspect.assert_not_called()
            with quality.daily_review(20250218):
                quality.quote_published(20250217)
                quality.quote_published(20250218)
                quality.quote_published(20250217)
                inspect.assert_not_called()
            self.assertEqual([c.args[0] for c in inspect.call_args_list], [20250217, 20250218])

    def test_clean_no_log_or_file_and_problem_persisted_once(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch.object(quality.Logger, 'warning') as warn:
            quality._report(20250217, [], root)
            warn.assert_not_called()
            self.assertFalse(list(root.iterdir()))
            findings = quality.detect(quotes([1], [1.]), quotes([1], [5.]).assign(date=20250214), {})
            quality._report(20250217, findings, root)
            warn.assert_called_once()
            self.assertIn('reset_to_one', warn.call_args.args[0])
            quality._report(20250217, findings, root)
            self.assertEqual(len(list(root.rglob('*.json'))), 1)
            with patch.object(quality, 'read_quotes', side_effect=OSError('unavailable')):
                quality.inspect_date(20250218)
            self.assertIn('incomplete', warn.call_args.args[0])
