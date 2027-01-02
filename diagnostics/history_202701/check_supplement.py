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

from src.data.util.prices import factors, supplement
from src.proj import PATH

__all__ = ['SupplementTest']


def quotes(codes, factors, price=10.):
    return pd.DataFrame(dict(secid=codes, adjfactor=factors, close=price, preclose=price, status=1.))


_ARCHIVE = PATH.resource / 'default_data/audit/adjfactor/20270102'


class SupplementTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'records.json'
        self.data = json.loads((_ARCHIVE / 'records.json').read_text())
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
        return supplement.AdjfactorBook(_ARCHIVE / 'records.json', content=self.path.read_bytes())

    def test_archived_inventory_matches_audit_digests(self):
        manifest = json.loads((_ARCHIVE / 'sha256.json').read_bytes())
        for name, digest in manifest.items():
            self.assertEqual(sha256((_ARCHIVE / name).read_bytes()).hexdigest(), digest, name)

    def test_active_book_is_self_contained_and_preserves_last_decision(self):
        book = supplement.AdjfactorBook()
        previous = supplement.AdjfactorBook(_ARCHIVE / 'records.json')
        self.assertEqual(book.dates(asof=20270101), ())
        self.assertEqual(book.dates(asof=20270102), (20251031,))
        self.assertEqual(book.select(20251031, asof=20270103), previous.select(20251031, asof=20270103))
        self.assertEqual(set(book.select(20251031, asof=20270103, preview=True)), {920305})
        active = PATH.resource / 'default_data/supplement/adjfactor'
        self.assertFalse((active / 'equity_history.json').exists())
        data = json.loads((active / 'records.json').read_bytes())
        case, = data['cases']
        self.assertEqual(case['ranges'], [dict(date=20251031, value=3.2584)])
        case['status'] = 'withdrawn'
        with self.assertRaisesRegex(ValueError, 'standalone'):
            supplement.AdjfactorBook(content=json.dumps(data).encode())

    def test_reviewed_inventory_is_bounded_and_dated(self):
        book = supplement.AdjfactorBook(_ARCHIVE / 'records.json')
        self.assertEqual(book.dates(asof=20261231), ())
        days = book.dates(asof=20270101)
        self.assertEqual(len(days), 19)
        selected = [v for day in days for v in book.select(day, asof=20270101).values()]
        self.assertEqual(len(selected), 173)
        self.assertEqual(len({v.case for v in selected}), 82)
        self.assertEqual(len({v.secid for v in selected}), 82)
        self.assertTrue(all(v.revision == 2 and v.prior for v in selected))
        self.assertNotIn(920300, book.select(20230601, asof=20270101))
        self.assertNotIn(920300, book.select(20230519, asof=20270101, preview=True))
        self.assertEqual(len(book.select(20251031, asof=20261231, preview=True)), 58)
        self.assertNotIn(300708, book.select(20250827, asof=20261231, preview=True))
        self.assertEqual(book.select(20250815, asof=20261231, preview=True)[300708].value, 2.676)

    def test_followup_review_scope_and_no_recovery_leak(self):
        book = supplement.AdjfactorBook(_ARCHIVE / 'records.json')
        days = book.dates(asof=20270102)
        rows = [v for d in days for v in book.select(d, asof=20270102).values()]
        self.assertEqual((len(days), len(rows), len({v.secid for v in rows})), (353, 507, 83))
        self.assertEqual(sum(v.case == 'A4-545-20210107' for v in rows), 334)
        self.assertEqual(sum(v.original is None for v in rows), 0)
        self.assertEqual(sum(v.case.startswith('B2-') for v in rows), 0)
        self.assertTrue(all(v.date < v.recovery for v in rows))
        self.assertNotIn(600018, book.select(20010523, asof=20270102))
        self.assertNotIn(920227, book.select(20261027, asof=20270102))
        self.assertNotIn(697, book.select(20260923, asof=20270102))
        self.assertNotIn(697, book.select(20251127, asof=20270102))
        self.assertNotIn(697, book.select(20251128, asof=20270101))
        self.assertNotIn(697, book.select(20251128, asof=20270102, preview=True))
        self.assertNotIn(920016, book.select(20241127, asof=20270102, preview=True))
        self.assertNotIn(920000, book.select(20251031, asof=20261231, preview=True))
        self.assertEqual({v.case.split('-')[0] for v in rows}, {'A1', 'A2', 'A3', 'A4', 'B1'})

    def test_reviewed_vendor_round_trip_preserves_rounded_exit(self):
        book = supplement.AdjfactorBook(_ARCHIVE / 'records.json')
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
        data = json.loads((_ARCHIVE / 'records.json').read_bytes())
        original = next(c for c in data['cases'] if c['evidence']['kind'] == 'A4')
        for field, value in [('recovery_factor', 4.561), ('events', [20210304]), ('rows_count', 333)]:
            case = deepcopy(original)
            case['evidence'][field] = value
            self.data['cases'] = [case]
            with self.assertRaises(ValueError):
                self.book()
        original['ranges'][0]['value'] = 4.56
        self.data['cases'] = [original]
        with self.assertRaises(ValueError):
            self.book()

    def test_equity_history_keeps_exit_and_rejects_drift(self):
        path = _ARCHIVE / 'equity_history.json'
        book = supplement.AdjfactorBook(path)
        self.assertEqual(book.dates(asof=20270101), ())
        self.assertEqual(sum(len(book.select(d, asof=20270102)) for d in book.dates(asof=20270102)), 13284)
        self.assertNotIn(736, book.select(20081128, asof=20270102))
        self.assertNotIn(736, book.select(20081205, asof=20270102))
        self.assertNotIn(600610, book.select(20261106, asof=20270102))
        self.assertEqual(book.select(20191231, asof=20270102)[545].value, 4.5265)
        self.assertNotIn(545, book.select(20200102, asof=20270102))
        self.assertNotIn(545, book.select(20210107, asof=20270102))
        self.assertEqual(supplement.AdjfactorBook(_ARCHIVE / 'records.json').select(20210107, asof=20270102)[545].value, 4.5595)
        data = json.loads(path.read_bytes())
        case = data['cases'][0]
        data['cases'] = [case]
        book = supplement.AdjfactorBook(path, content=json.dumps(data).encode())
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
        case['ranges'][0]['value'] = 0.75
        proofs = supplement.quote_proofs(data['proofs_sha256'], folder=_ARCHIVE / 'evidence')
        payload = json.dumps(supplement._expand_ranges(case, proofs[case['case']]),
                             sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        self.data = data
        case['evidence']['rows_sha256'] = sha256(payload).hexdigest()
        self.data['cases'] = [case]
        with self.assertRaisesRegex(ValueError, 'reviewed anchor'):
            self.book()

    @staticmethod
    def _action_case(kind: str) -> dict:
        # Exercise both schemas independently of the vendor revisions removed from production.
        sid = 920016
        def digest(day, factor, preclose, close):
            return supplement.row_digest(day, sid, sid, factor, preclose, close, 1.)
        notice = dict(day=20241119, title='test', url='https://example.org')
        evidence = dict(kind=kind, list_dt=20240913, implementation=notice, prior_date=20241126, prior_raw=sid,
                        prior_digest=digest(20241126, None, 29.39, 29.95), prior_close=29.95, preclose=29.82,
                        recovery=20241205, recovery_raw=sid, recovery_factor=1.0044,
                        recovery_digest=digest(20241205, 1.0044, 28.64, 28.26), corroboration=[20241225, 20250106])
        if kind == 'M':
            evidence.update(action='missing_ex', anchor_date=20241105, anchor_raw=sid, anchor_factor=1.,
                            anchor_digest=digest(20241105, 1., 25.4, 27.), ex_date=20241127, record_date=20241126)
        else:
            evidence.update(action='rights', shares_before=100, shares_after=120,
                            steps=[20241205], followup=notice)
        old = None if kind == 'M' else 1.
        return dict(case='sample', secid=sid, raw_secid=sid, revision=1, status='confirmed', available_from=20250107,
                    decision=dict(reviewer='fixture', basis='test', approved_from=20270102,
                                  reviewed_at='2027-01-01T12:00:00+08:00'), evidence=evidence,
                    rows=[dict(trade_date=20241127, original=old, value=1.0044,
                               digest=digest(20241127, old, 29.82, 28.38))])

    def test_published_a1_corrections_retire_only_repaired_rows(self):
        book = supplement.AdjfactorBook(_ARCHIVE / 'records.json')
        before = book.select(20251031, asof=20270102)
        after = book.select(20251031, asof=20270103)
        self.assertEqual({s for s, v in after.items() if v.case.startswith('A1-')}, {920305})
        self.assertEqual(after, book.select(20251031, asof=20270103, preview=True))
        self.assertEqual(len(before.keys() - after.keys() - {920018}), 56)
        self.assertEqual(after[920305].value, 3.2584)
        self.assertNotIn(920007, after)
        self.assertNotIn(920179, after)

    def test_delayed_adjustment_and_round_trip(self):
        book = supplement.AdjfactorBook(_ARCHIVE / 'records.json')
        days = book.dates(asof=20270103)
        rows = [v for d in days for v in book.select(d, asof=20270103).values()]
        self.assertEqual((len(days), len(rows), len({v.secid for v in rows})), (1, 1, 1))
        self.assertIn(920018, book.select(20251031, asof=20270102))
        self.assertNotIn(920018, book.select(20251031, asof=20270103, preview=True))
        self.assertEqual({v.secid for v in rows}, {920305})
        early = supplement.AdjfactorBook(_ARCHIVE / 'equity_history.json')
        self.assertEqual(len(early.dates(asof=20270102)), 6944)
        self.assertEqual(early.dates(asof=20270103), ())
        self.assertFalse(early.select(19970102, asof=20270103, preview=True))
        for day, sid in ((20210107, 545), (20250217, 302132), (20260529, 688109), (20260706, 2012)):
            self.assertNotIn(sid, book.select(day, asof=20270103, preview=True))
        # Reproduce the prior review without letting retired cases enter the active book.
        full = json.loads((_ARCHIVE / 'records.json').read_text())
        self.data['cases'] = [c for c in full['cases'] if c['status'] != 'withdrawn']
        book = self.book()
        self.assertEqual(book.select(20260529, asof=20270103)[688109].value, 1.5459)
        self.assertEqual(book.select(20260601, asof=20270103)[688109].value, 1.5509)
        self.assertEqual(book.select(20260706, asof=20270103)[2012].value, 5.3033)
        self.assertNotIn(2012, book.select(20260923, asof=20270103))
        self.assertEqual(book.select(20260706, asof=20270103)[2012].last_control, 20260928)
        self.data['cases'] = [c for c in self.data['cases'] if c['secid'] == 603014 and c['evidence']['kind'] == 'B3']
        book = self.book()
        frames = {day: quotes([603014], [factor], price).assign(preclose=pre)
                  for day, factor, price, pre in [(20251017, 1., 38.61, 39.59), (20251103, 1., 42.3, 38.45),
                                                  (20251106, 1.0042, 45.9, 44.68), (20251107, 1.0042, 45.27, 45.9),
                                                  (20251110, 1.0042, 43.75, 45.27)]}
        result = book.read(20251103, asof=20270103, reader=frames.__getitem__)
        self.assertEqual(result.applied, (603014,))
        self.assertFalse(result.issues)
        self.assertEqual(factors.effective_factors(result.quotes, 20251103).item(), 1.0042)
        self.assertEqual(frames[20251103].adjfactor.item(), 1.)
        # An approved value must also seed the next missing quote in the same listing.
        example = pd.concat([result.quotes.assign(date=20251103),
                             quotes([603014], [np.nan]).assign(date=20251104)], ignore_index=True)
        listing = pd.DataFrame(dict(secid=[603014], list_dt=[20250101], delist_dt=[0]))
        with patch.object(factors.DB, 'load', return_value=listing):
            self.assertEqual(factors.effective_factors(example).tolist(), [1.0042, 1.0042])
        frames[20251110].loc[0, 'close'] = 43.74
        result = book.read(20251103, asof=20270103, reader=frames.__getitem__)
        self.assertEqual(result.issues, {603014: 'corroboration_changed'})
        self.assertFalse(result.applied)
        self.data['cases'][0]['evidence']['events'][0]['cash'] = .3
        with self.assertRaisesRegex(ValueError, 'Inconsistent cash adjustment'):
            self.book()

    def test_missing_action_requires_exact_null_prior_and_last_valid_anchor(self):
        self.data['schema'] = 1
        self.data['cases'] = [self._action_case('M')]
        book = self.book()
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
            with patch.object(factors.DB, 'load', side_effect=AssertionError('Unexpected fallback')):
                self.assertEqual(factors.effective_factors(result.quotes, 20241127).item(), 1.0044)
            for day, problem in [(20241105, 'anchor_changed'), (20241126, 'prior_changed'),
                                 (20241127, 'source_changed'), (20241205, 'recovery_changed')]:
                saved = frames[day].adjfactor.item()
                frames[day].loc[0, 'adjfactor'] = 2.
                result = book.read(20241127, asof=20270102)
                self.assertEqual(result.issues, {920016: problem})
                self.assertFalse(result.applied)
                frames[day].loc[0, 'adjfactor'] = saved

    def test_reject_missing_action_evidence_and_unverified_steps(self):
        self.data['schema'] = 1
        for kind, field, value in [('M', 'anchor_date', 20261130), ('M', 'ex_date', 20230101),
                                   ('B2', 'steps', []), ('B2', 'corroboration', [])]:
            case = self._action_case(kind)
            self.data['cases'] = [case]
            self.book()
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
            self.case['ranges'][0]['value'] = value
            with self.assertRaises(ValueError):
                self.book()

    def test_revision_can_only_share_an_earlier_range_of_the_same_case(self):
        self.data['cases'].append(self.confirmed)
        self.assertEqual(self.confirmed['ranges_from'], 1)
        self.assertTrue(self.book().select(20250217, asof=20270101))
        for change in [dict(ranges_from=2), dict(case='different'), dict(raw_secid=1),
                       dict(ranges=self.case['ranges'])]:
            self.data['cases'][1] = dict(self.confirmed, **change)
            with self.assertRaisesRegex(ValueError, 'range revision'):
                self.book()

    def test_explicit_ranges_require_exact_evidence(self):
        span = self.case['ranges'][0]
        self.assertEqual(span, dict(start=20250217, end=20250221, count=5, value=5.976))
        for change in [dict(start=20250214), dict(end=20250224), dict(count=4), dict(count=6)]:
            self.case['ranges'] = [dict(span, **change)]
            with self.assertRaisesRegex(ValueError, 'range'):
                self.book()
        self.case['ranges'] = [span, span]
        with self.assertRaisesRegex(ValueError, 'range'):
            self.book()
        self.case['ranges'] = [span]
        self.data['proofs_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'quote evidence'):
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
