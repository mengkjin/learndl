"""Stock supplement isolation and quiet incremental quote checks."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.util.prices import quality, supplement
from src.proj import PATH

__all__ = ['SupplementTest', 'QualityTest']


def quotes(codes, factors, price=10.):
    return pd.DataFrame(dict(secid=codes, adjfactor=factors, close=price, preclose=price, status=1.))


class SupplementTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'records.json'
        self.data = json.loads((PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'records.json').read_text())
        self.case = next(c for c in self.data['cases'] if c['case'].startswith('A2-'))
        self.confirmed = next(c for c in self.data['cases'] if c['case'] == self.case['case']
                              and c['status'] == 'confirmed')
        self.data['cases'] = [self.case]
        self.first = quotes([302132, 1], [1., 2.])
        self.first.loc[0, ['preclose', 'close']] = [72.18, 68.01]
        self.recovery = quotes([302132], [5.976], 64.80)
        self.recovery.loc[0, 'preclose'] = 65.8
        self.prior = quotes([300114], [5.976], 72.18).assign(preclose=72.30)
        frames = {20250214: self.prior, 20250217: self.first, 20250224: self.recovery}
        self.enterContext(patch.object(supplement, 'read_quotes', side_effect=frames.__getitem__))

    def book(self):
        self.path.write_text(json.dumps(self.data))
        return supplement.AdjfactorBook(self.path)

    def test_reviewed_inventory_is_bounded_and_dated(self):
        book = supplement.AdjfactorBook()
        self.assertEqual(book.dates(asof=20261231), ())
        days = book.dates(asof=20270101)
        self.assertEqual(len(days), 29)
        selected = [v for day in days for v in book.select(day, asof=20270101).values()]
        self.assertEqual(len(selected), 404)
        self.assertEqual(len({v.case for v in selected}), 303)
        self.assertEqual(len({v.secid for v in selected}), 302)
        self.assertTrue(all(v.revision == 2 and v.prior for v in selected))
        self.assertNotIn(920300, book.select(20230601, asof=20270101))
        self.assertEqual(book.select(20230519, asof=20270101)[920300].raw, 430300)
        self.assertEqual(len(book.select(20251031, asof=20261231, preview=True)), 277)
        self.assertNotIn(300708, book.select(20250827, asof=20261231, preview=True))
        self.assertEqual(book.select(20250815, asof=20261231, preview=True)[300708].value, 2.676)

    def test_followup_review_scope_and_no_recovery_leak(self):
        book = supplement.AdjfactorBook()
        days = book.dates(asof=20270102)
        rows = [v for d in days for v in book.select(d, asof=20270102).values()]
        self.assertEqual((len(days), len(rows), len({v.secid for v in rows})), (605, 2806, 322))
        self.assertEqual(sum(v.case == 'A4-545-20210107' for v in rows), 334)
        self.assertEqual(sum(v.original is None for v in rows), 38)
        self.assertEqual(sum(v.case.startswith('B2-') for v in rows), 2030)
        self.assertTrue(all(v.date < v.recovery for v in rows))
        self.assertNotIn(600018, book.select(20010523, asof=20270102))
        self.assertNotIn(920227, book.select(20261027, asof=20270102))
        self.assertNotIn(697, book.select(20260923, asof=20270102))
        self.assertNotIn(697, book.select(20251127, asof=20270102))
        self.assertNotIn(697, book.select(20251128, asof=20270101))
        self.assertEqual(book.select(20251128, asof=20270102)[697].value, 3.8896)
        step = book.select(20251201, asof=20270102)[697]
        self.assertEqual((step.original, step.value), (3.8576, 3.8896))

    def test_reviewed_vendor_round_trip_preserves_rounded_exit(self):
        book = supplement.AdjfactorBook()
        frames = {
            20210106: quotes([545], [4.5595], 3.50).assign(preclose=3.70),
            20210107: quotes([545], [4.283], 3.40).assign(preclose=3.50),
            20220527: quotes([545], [4.283], 3.84).assign(preclose=3.78),
            20220530: quotes([545], [4.56], 4.01).assign(preclose=3.84),
        }
        for day in (20200102, 20210106, 20220530):
            self.assertNotIn(545, book.select(day, asof=20270102))
        for day in (20210107, 20220527):
            self.assertNotIn(545, book.select(day, asof=20270101, preview=True))
            result = book.read(day, asof=20270102, reader=frames.__getitem__)
            self.assertEqual(result.applied, (545,))
            self.assertEqual(result.quotes.adjfactor.item(), 4.5595)
            self.assertEqual(frames[day].adjfactor.item(), 4.283)
        frames[20220530].loc[0, 'adjfactor'] = 4.5595
        changed = book.read(20210107, asof=20270102, reader=frames.__getitem__)
        self.assertEqual(changed.issues, {545: 'recovery_changed'})
        self.assertFalse(changed.applied)
        data = json.loads((PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'records.json').read_bytes())
        original = next(c for c in data['cases'] if c['evidence']['kind'] == 'A4')
        for field, value in [('recovery_factor', 4.561), ('events', [20210304]), ('rows_count', 333)]:
            case = deepcopy(original)
            case['evidence'][field] = value
            self.data['cases'] = [case]
            with self.assertRaises(ValueError):
                self.book()
        original['rows'][1]['value'] = 4.56
        self.data['cases'] = [original]
        with self.assertRaises(ValueError):
            self.book()

    def test_equity_history_keeps_exit_and_rejects_drift(self):
        path = PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'equity_history.json'
        book = supplement.AdjfactorBook(path)
        self.assertEqual(book.dates(asof=20270101), ())
        self.assertEqual(sum(len(book.select(d, asof=20270102)) for d in book.dates(asof=20270102)), 13284)
        self.assertNotIn(736, book.select(20081128, asof=20270102))
        self.assertNotIn(736, book.select(20081205, asof=20270102))
        self.assertNotIn(600610, book.select(20261106, asof=20270102))
        self.assertEqual(book.select(20191231, asof=20270102)[545].value, 4.5265)
        self.assertNotIn(545, book.select(20200102, asof=20270102))
        self.assertNotIn(545, book.select(20210107, asof=20270102))
        self.assertEqual(supplement.AdjfactorBook().select(20210107, asof=20270102)[545].value, 4.5595)
        data = json.loads(path.read_bytes())
        case = data['cases'][0]
        data['cases'] = [case]
        book = supplement.AdjfactorBook(content=json.dumps(data).encode())
        before = quotes([736], [1.071], 7.94).assign(preclose=7.56)
        anchor = quotes([736], [1.138], 7.46).assign(preclose=7.94)
        lookup = {20071019: before, 20081205: anchor}
        repaired = book.read(20071019, asof=20270102, reader=lookup.__getitem__)
        self.assertEqual(repaired.applied, (736,))
        self.assertAlmostEqual(repaired.quotes.adjfactor.item(), 1.138 / 1.49414)
        self.assertEqual(before.adjfactor.item(), 1.071)
        anchor.loc[0, 'adjfactor'] = 1.
        self.assertEqual(book.read(20071019, asof=20270102, reader=lookup.__getitem__).issues,
                         {736: 'recovery_changed'})
        before.loc[0, 'adjfactor'] = 1.
        self.assertEqual(book.read(20071019, asof=20270102, reader=lookup.__getitem__).issues,
                         {736: 'source_changed'})
        case['rows'][0]['value'] = 0.75
        payload = json.dumps(case['rows'], sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        case['evidence']['rows_sha256'] = sha256(payload).hexdigest()
        self.data['cases'] = [case]
        with self.assertRaisesRegex(ValueError, 'reviewed anchor'):
            self.book()

    def test_missing_action_requires_exact_null_prior_and_last_valid_anchor(self):
        book = supplement.AdjfactorBook()
        frames = {
            20241105: quotes([920016], [1.], 27.).assign(preclose=25.40),
            20241126: quotes([920016], [np.nan], 29.95).assign(preclose=29.39),
            20241127: quotes([920016], [np.nan], 28.38).assign(preclose=29.82),
            20241205: quotes([920016], [1.0044], 28.26).assign(preclose=28.64),
        }
        with patch.object(supplement, 'read_quotes', side_effect=frames.__getitem__):
            for day in (20241126, 20241205):
                self.assertFalse(book.read(day, asof=20270102).applied)
            self.assertFalse(book.read(20241127, asof=20270101).applied)
            result = book.read(20241127, asof=20270102)
            self.assertEqual(result.applied, (920016,))
            self.assertEqual(result.quotes.adjfactor.item(), 1.0044)
            self.assertTrue(pd.isna(frames[20241127].adjfactor.item()))
            for day, problem in [(20241105, 'anchor_changed'), (20241126, 'prior_changed'),
                                 (20241127, 'source_changed'), (20241205, 'recovery_changed')]:
                saved = frames[day].adjfactor.item()
                frames[day].loc[0, 'adjfactor'] = 2.
                result = book.read(20241127, asof=20270102)
                self.assertEqual(result.issues, {920016: problem})
                self.assertFalse(result.applied)
                frames[day].loc[0, 'adjfactor'] = saved

    def test_reject_missing_action_evidence_and_unverified_steps(self):
        cases = json.loads((PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'records.json').read_bytes())
        for kind, field, value in [('M', 'anchor_date', 20261130), ('M', 'ex_date', 20230101),
                                   ('B2', 'steps', []), ('B2', 'corroboration', [])]:
            case = deepcopy(next(c for c in cases['cases'] if c['evidence']['kind'] == kind))
            case['evidence'][field] = value
            self.data['cases'] = [case]
            with self.assertRaises(ValueError):
                self.book()

    def test_bounded_no_lookahead_no_mutation(self):
        book = self.book()
        before = self.first.copy()
        self.assertFalse(book.read(20250217, asof=20261231).applied)
        self.assertFalse(book.read(20250217, asof=20250224, preview=True).applied)
        result = book.read(20250217, asof=20250225, preview=True)
        self.assertEqual(result.applied, (302132,))
        self.assertEqual(result.quotes.adjfactor.tolist(), [5.976, 2.])
        self.assertFalse(book.read(20250224, asof=20261231, preview=True).applied)
        pd.testing.assert_frame_equal(self.first, before)

    def test_approval_and_withdrawal(self):
        self.confirmed['decision'].update(approved_from=20250301, reviewed_at='2025-02-28T15:00:00+08:00')
        self.data['cases'].append(self.confirmed)
        self.data['cases'].append(dict(self.case, revision=3, status='withdrawn',
                                       decision=dict(reviewer='fixture', basis='test', approved_from=20250401)))
        book = self.book()
        self.assertFalse(book.select(20250217, asof=20250228))
        self.assertTrue(book.read(20250217, asof=20250301).applied)
        self.assertFalse(book.select(20250217, asof=20250401))

    def test_review_cannot_be_backdated_or_cross_changed_prior_quote(self):
        self.data['cases'].append(self.confirmed)
        book = self.book()
        self.assertEqual(book.read(20250217, asof=20270101).applied, (302132,))
        self.prior.loc[0, 'adjfactor'] = 1.
        self.assertEqual(book.read(20250217, asof=20270101).issues, {302132: 'prior_changed'})
        self.confirmed['decision']['approved_from'] = 20261231
        with self.assertRaisesRegex(ValueError, 'dated review'):
            self.book()

    def test_conflict_and_invalid_values(self):
        self.data['cases'].append(deepcopy(self.case))
        with self.assertRaises(ValueError):
            self.book()
        self.data['cases'].pop()
        for value in (0, -1, np.inf, np.nan, 123.):
            self.case['rows'][0]['value'] = value
            with self.assertRaises(ValueError):
                self.book()

    def test_guard_both_ends(self):
        book = self.book()
        for frame, col, value, reason in [
            (self.first, 'close', 68., 'source_changed'),
            (self.recovery, 'preclose', 65., 'recovery_changed'),
            (self.first, 'adjfactor', 5.976, 'vendor_converged'),
        ]:
            with self.subTest(reason=reason):
                original = frame.loc[0, col]
                frame.loc[0, col] = value
                result = book.read(20250217, asof=20261231, preview=True)
                self.assertFalse(result.applied)
                self.assertEqual(result.issues, {302132: reason})
                frame.loc[0, col] = original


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
