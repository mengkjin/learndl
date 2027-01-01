"""Exercise whole-row selection and availability of supported financial versions."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.data.download.tushare.basic.financial_store import daily_financial_download, record_snapshot
from src.data.loader import financial_data as fin
from src.data.loader import financial_pit
from src.data.loader.financial_pit import FinancialPIT
from src.data.loader.financial_supplements import FinancialSupplements
from src.data.loader.financial_versions import (
    FinancialVersions, active_financial_versions, canonical_dates, exclude_vendor_versions, source_row_digest,
)
from src.ops.financial_pit_scan import audit_period
from src.ops.financial_pit_triage import _local_evidence
from src.ops.financial_version_replay import ReplayDifference, verify_disclosure_boundaries
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM, version_columns

__all__ = []


class FinancialVersionOverlayTest(unittest.TestCase):
    def test_legacy_availability_does_not_break_active_same_disclosure_ties(self):
        rows = pd.DataFrame({'secid': [1, 1], 'end_date': [20251231, 20251231],
                             'ann_date': [20260420, 20260420], '_vendor_order': [20260420, 20260420],
                             'available_date': [20260420, 20260422], '_flag': [1, 1], 'eps': [1., 2.]})
        self.assertEqual(len(fin._latest_filings(rows, 20260421)[1]), 1)
        self.assertEqual(len(fin._latest_filings(rows, 20260422)[1]), 2)

    def test_exact_exclusion_keeps_old_peer_and_allows_later_legal_versions(self):
        prior = self.raw.iloc[[0]].assign(bps=2.)
        bad = prior.assign(bps=999.)
        corrected = prior.assign(bps=3.)
        day = int(prior.ann_date.iloc[0])
        issuer = int(prior.secid.iloc[0])
        rules = {('indicator', self.period): {(issuer, day): {source_row_digest(bad.iloc[0].to_dict())}}}
        first = version_columns(pd.concat([prior, bad, bad, corrected], ignore_index=True))
        first[AVAILABLE_FROM] = pd.array([None, 20200908, 20200910, 20200912], dtype='Int64')
        first[REPLACED_FROM] = pd.array([20200908, 20200910, 20200912, None], dtype='Int64')
        with patch('src.data.loader.financial_versions.vendor_exclusions', return_value=rules):
            visible = exclude_vendor_versions(first, 'indicator', self.period)
            self.assertEqual(visible.bps.tolist(), [2., 3.])
            self.assertEqual(visible[REPLACED_FROM].iloc[0], 20200912)
            before, _ = self.resolve(first, [], 20200910)
            after, _ = self.resolve(first, [], 20200912)
            self.assertEqual(before.bps.tolist(), [2.])
            self.assertEqual(after.bps.tolist(), [3.])
        self.assertEqual(first.bps.tolist(), [2., 999., 999., 3.])

    def test_reviewed_floor_gates_the_same_source_row_in_both_readers(self):
        vendor, starts, later = 20200908, 20200909, 20200910
        original = self.raw.iloc[[0]].assign(f_ann_date=self.early, report_type='1', n_income_attr_p=10.)
        first = original.assign(f_ann_date=vendor, n_income_attr_p=20.)
        newer = first.assign(n_income_attr_p=21.)
        other = first.assign(secid=977, ts_code='000977.SZ')
        unfetched = first.assign(n_income_attr_p=22.)
        rows = version_columns(pd.concat([original, first, newer, other, unfetched], ignore_index=True))
        rows[AVAILABLE_FROM] = pd.array([None, vendor, later, vendor, 20200911], dtype='Int64')
        rows[REPLACED_FROM] = pd.array([None, later, None, None, None], dtype='Int64')
        digest = source_row_digest(first.iloc[0].to_dict())
        late_digest = source_row_digest(unfetched.iloc[0].to_dict())
        floors = {('income', self.period): {(976, vendor, digest): starts, (976, vendor, late_digest): starts}}
        with (patch.object(fin, 'vendor_availability_floors', return_value=floors),
              patch('src.data.loader.financial_versions.vendor_availability_floors', return_value=floors),
              patch.object(fin.DB, 'load', return_value=rows)):
            ordinary = fin.IS.data_loader(self.period, 'income').set_index('end_date')
            legacy = fin._vendor_availability(canonical_dates(ordinary, 'f_ann_date'))
            self.assertEqual(legacy.loc[legacy.secid.eq(976), 'available_date'].tolist(),
                             [self.early, starts, later, 20200911])
            self.assertEqual(legacy.loc[legacy.secid.eq(977), 'available_date'].tolist(), [vendor])
            for day, value in ((vendor, 10.), (starts, 20.), (later, 21.)):
                reviewed, conflicts = self.resolve(rows, [], day, table='income')
                self.assertTrue(conflicts.empty)
                self.assertEqual(reviewed.at[(976, self.period), 'n_income_attr_p'], value)
                self.assertEqual(reviewed.at[(977, self.period), 'n_income_attr_p'], 20.)
        self.assertEqual(rows.at[1, AVAILABLE_FROM], vendor)

        self.addCleanup(fin.IS.clear_all)
        fin.IS.clear_all()
        first_download = version_columns(pd.concat([original, first], ignore_index=True))
        with (patch.object(fin, 'vendor_availability_floors', return_value=floors),
              patch('src.data.loader.financial_versions.vendor_availability_floors', return_value=floors),
              patch.object(fin.DB, 'load', return_value=first_download)):
            def amount() -> list:
                prepared = fin._prepare_filings(fin.IS, (self.period,), 'income', 'n_income_attr_p')
                selected = fin._select_pit_rows(prepared, 'n_income_attr_p', vendor, 'income')
                return selected.xs(976, level='secid')['n_income_attr_p'].tolist()

            with fin.financial_replay_v2_inputs():
                self.assertEqual(amount(), [20.])
            self.assertEqual(amount(), [10.])
            with fin.financial_replay_v2_inputs():
                self.assertEqual(amount(), [20.])
            with fin.financial_replay_legacy_inputs():
                supplements = fin.IS.supplements
                assert supplements is not None
                self.assertNotIn('income/n_income_attr_p/600240/20250331/20250430', supplements.replay_inputs())
            self.assertEqual(amount(), [10.])

    def test_cash_flow_inputs_keep_recovered_filings_alongside_timed_vendor_rows(self):
        raw = version_columns(self.raw.iloc[[0]].assign(
            f_ann_date=self.revision, comp_type='1', report_type='1', total_profit=20.,
        ))
        raw[AVAILABLE_FROM] = pd.array([20230701], dtype='Int64')
        recovered = pd.DataFrame({
            'secid': [977], 'end_date': [self.period], 'ann_date': [self.early], 'comp_type': ['1'],
            'total_profit': [10.], '_flag': [-2], '_until': [self.revision],
        })
        supplements = fin.IS.supplements
        assert supplements is not None and supplements.recovered is not None
        with (patch.object(fin.IS, 'get', return_value=raw),
              patch.object(supplements.recovered, 'filings', return_value=recovered)):
            rows = fin._statement_rows(fin.IS, self.period, fin.INCOME_FIELDS)
            _, before = fin._latest_filings(rows, self.early)
            _, after = fin._latest_filings(rows, 20230701)
        self.assertEqual(before.set_index('secid').total_profit.to_dict(), {977: 10.})
        self.assertEqual(after.set_index('secid').total_profit.to_dict(), {976: 20.})

    def setUp(self):
        self.file = Path(self.enterContext(TemporaryDirectory())) / 'versions.feather'
        self.period = 20200630
        self.early = 20200831
        self.revision = 20230630
        self.raw = pd.DataFrame(
            [dict(secid=976, end_date=self.period, ts_code='000976.SZ', ann_date=self.early,
                  update_flag=1, eps=.1132, bps=1.),
             dict(secid=976, end_date=self.period, ts_code='000976.SZ', ann_date=self.early,
                  update_flag=1, eps=.1132, bps=2.)],
        )
        self.candidates = '|'.join(sorted(map(source_row_digest, self.raw.to_dict('records'))))

    def entry(self, operation, published, available, *, eps=.1132, bps=None):
        picked = source_row_digest(self.raw.iloc[-1].to_dict()) if operation == 'select' else ''
        return dict(table='indicator', fields='eps', secid=976, end_date=self.period, vendor_date=self.early,
                    published_date=published, available_date=available, eligible_from=available,
                    operation=operation, candidates=self.candidates, selected=picked, eps=eps, bps=bps,
                    ann_date=self.early,
                    ts_code='000976.SZ', update_flag=99, status='confirmed', evidence='verified statements')

    def resolve(self, raw, entries, day, table='indicator', auxiliary=None):
        columns = list(self.entry('select', self.early, self.early))
        if any('eligible_until' in entry for entry in entries):
            columns.append('eligible_until')
        pd.DataFrame(entries, columns=columns).to_feather(self.file)
        policy = FinancialPIT(FinancialVersions(self.file), None)
        sources = auxiliary or {}
        with patch.object(financial_pit, '_read', side_effect=lambda source, _period: (
                raw if source == table else sources.get(source, pd.DataFrame()))):
            return policy.statement(table, self.period, day)

    def test_verified_original_and_revision_replace_early_overwrite(self):
        corrections = [self.entry('replace', self.early, 20200901, eps=.1089),
                       self.entry('add', self.revision, 20230701)]
        first, _ = self.resolve(self.raw, corrections, self.early)
        self.assertTrue(first.eps.isna().all())
        self.assertTrue(first['_whole_blocked'].all())
        visible, _ = self.resolve(self.raw, corrections, 20200901)
        self.assertEqual(visible.eps.tolist(), [.1089])
        later, _ = self.resolve(self.raw, corrections, 20230701)
        self.assertEqual(later.eps.tolist(), [.1132])
        self.assertNotIn('bps', later.dropna(axis=1).columns)

    def test_late_evidence_keeps_original_dates_and_requires_exact_live_rows(self):
        day = 20200910
        late = self.raw.iloc[[0]].assign(ann_date=20200830, bps=8.)
        digest = source_row_digest(late.iloc[0].to_dict())
        entry = self.entry('select', self.early, self.early, bps=2.)
        pd.DataFrame([dict(entry, late_from=day, late_candidate=digest)]).to_feather(self.file)
        view = FinancialPIT(FinancialVersions(self.file), None)
        self.assertIn(day, view.versions.events('indicator', (self.period,)))
        history = version_columns(pd.concat([self.raw, late], ignore_index=True))
        history.loc[2, AVAILABLE_FROM] = day
        raw = history
        with patch.object(financial_pit, '_read', side_effect=lambda table, _: (
                raw if table == 'indicator' else pd.DataFrame())):
            issues, counts = audit_period(view, 'indicator', self.period, day)
            self.assertEqual(issues, [])
            self.assertEqual(counts['standard_unique'], 2)
            for at in (self.early, day - 1, day, day + 1):
                rows, conflicts = view.statement('indicator', self.period, at)
                self.assertTrue(conflicts.empty)
                self.assertEqual(rows.bps.tolist(), [2.])
                self.assertEqual(rows.available_date.tolist(), [self.early])
                self.assertNotIn('late_from', rows)
                self.assertNotIn('late_candidate', rows)
            for raw in (history.iloc[:2], history.assign(bps=[1., 2., 9.]),
                        history.assign(**{AVAILABLE_FROM: [None, None, day - 1]}),
                        pd.concat([history, history.iloc[[2]].assign(bps=9.)], ignore_index=True)):
                rows, conflicts = view.statement('indicator', self.period, day)
                self.assertFalse(conflicts.empty)
                self.assertTrue(rows['_whole_blocked'].all())
            raw = history.iloc[:2]
            issues, _ = audit_period(view, 'indicator', self.period, day)
            self.assertEqual({(i['from'], i['kind']) for i in issues}, {(day, 'evidence'), (day, 'conflict')})
            raw = history.iloc[:1]
            issues, _ = audit_period(view, 'indicator', self.period, day)
            evidence = [i for i in issues if i['kind'] == 'evidence']
            self.assertEqual([(i['from'], i['through']) for i in evidence], [(self.early, day - 1), (day, day)])
            with patch('src.ops.financial_pit_triage._source_rows', return_value={976: {digest}}):
                matches = [m for _, _, m, _ in _local_evidence(evidence, view.versions, [])]
            self.assertEqual(matches, [[], [digest]])
            raw = pd.concat([history, self.raw.iloc[[0]].assign(ann_date=self.revision, bps=3.)], ignore_index=True)
            self.assertEqual(view.statement('indicator', self.period, self.revision)[0].bps.tolist(), [3.])

    def test_late_evidence_requires_a_distinct_digest_and_later_date(self):
        entry = self.entry('select', self.early, self.early, bps=2.)
        for fields in (dict(late_from=20200910), dict(late_candidate='a' * 64),
                       dict(late_from=20200910, late_candidate=entry['selected']),
                       dict(late_from=self.early, late_candidate='a' * 64)):
            pd.DataFrame([{**entry, **fields}]).to_feather(self.file)
            with self.assertRaisesRegex(ValueError, 'Invalid late indicator evidence'):
                FinancialVersions(self.file)

    def test_reappearing_late_digest_cannot_hide_premature_history(self):
        day = 20200910
        late = self.raw.iloc[[0]].assign(ann_date=20200830, bps=8.)
        digest = source_row_digest(late.iloc[0].to_dict())
        entry = self.entry('select', self.early, self.early, bps=2.)
        pd.DataFrame([dict(entry, late_from=day, late_candidate=digest)]).to_feather(self.file)
        view = FinancialPIT(FinancialVersions(self.file), None)
        history = version_columns(pd.concat([self.raw, late, late], ignore_index=True))
        history.loc[2, REPLACED_FROM] = self.early
        history.loc[3, AVAILABLE_FROM] = day
        with patch.object(financial_pit, '_read', side_effect=lambda table, _: (
                history if table == 'indicator' else pd.DataFrame())):
            before, _ = audit_period(view, 'indicator', self.period, 20200829)
            self.assertEqual(before, [])
            self.assertTrue(view.statement('indicator', self.period, 20200830)[0].empty)
            self.assertTrue(view.observations('indicator', self.period, day, include_superseded=True).bps.ne(8.).all())
            for at in (self.early, day - 1, day):
                rows, conflicts = view.statement('indicator', self.period, at)
                self.assertFalse(conflicts.empty)
                self.assertTrue(rows['_whole_blocked'].all())
            issues, _ = audit_period(view, 'indicator', self.period, day)
            self.assertIn((20200830, 'evidence', True), {(i['from'], i['kind'], i['blocking']) for i in issues})
            # Moving the bad episode into the future must not invalidate the prior selection.
            history.loc[2, AVAILABLE_FROM] = day - 1
            history.loc[2, REPLACED_FROM] = day
            self.assertEqual(view.statement('indicator', self.period, day - 2)[0].bps.tolist(), [2.])
            self.assertTrue(view.statement('indicator', self.period, day)[0]['_whole_blocked'].all())

    def test_full_row_and_candidate_guard_cover_all_fields(self):
        correction = self.entry('select', self.early, self.early, bps=2.)
        chosen, conflicts = self.resolve(self.raw, [correction], self.early)
        self.assertTrue(conflicts.empty)
        self.assertEqual(chosen[['eps','bps']].to_numpy().tolist(), [[.1132, 2.]])
        changed = self.raw.assign(bps=[3., 2.])
        chosen, conflicts = self.resolve(changed, [correction], self.early)
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(chosen.bps.isna().all())
        self.assertTrue(chosen.eps.isna().all())
        self.assertTrue(chosen['_whole_blocked'].all())
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: changed if t=='indicator' else pd.DataFrame()):
            with patch.object(fin.Logger, 'warning') as warning:
                actual = fin._whole_values(FinancialPIT(FinancialVersions(self.file), None), 'indicator',
                                           self.period, self.early, ('eps',))
                self.assertTrue(actual.eps.isna().all())
                warning.assert_called_once()

    def test_vendor_revision_takes_over(self):
        newer = self.raw.iloc[[1]].assign(ann_date=20230715, eps=.118)
        raw = pd.concat([self.raw, newer], ignore_index=True)
        corrections = [self.entry('replace', self.early, 20200901, eps=.1089),
                       self.entry('add', self.revision, 20230701)]
        visible, _ = self.resolve(raw, corrections, 20230715)
        self.assertEqual(visible.eps.tolist(), [.118])

    def test_provisional_move_is_dated_and_bound_to_the_entire_original_row(self):
        first = self.entry('select', self.early, self.early, bps=1.)
        first['selected'] = source_row_digest(self.raw.iloc[0].to_dict())
        revision = self.entry('move', self.revision, 20230701, bps=2.)
        revision['selected'] = source_row_digest(self.raw.iloc[1].to_dict())
        revision['status'] = 'provisional'
        before, conflicts = self.resolve(self.raw, [first, revision], self.revision)
        self.assertTrue(conflicts.empty)
        self.assertEqual(before.bps.tolist(), [1.])
        later, conflicts = self.resolve(self.raw, [first, revision], 20230701)
        self.assertTrue(conflicts.empty)
        self.assertEqual(later.bps.tolist(), [2.])
        self.assertEqual(later.date_quality.tolist(), ['provisional'])
        with self.assertRaisesRegex(ValueError, 'payload differs'):
            self.resolve(self.raw, [first, dict(revision, bps=3.)], 20230701)
        drifted, peers = self.resolve(self.raw.assign(bps=[1., 3.]), [first, revision], 20230701)
        self.assertEqual(len(peers), 2)
        self.assertTrue(drifted['_whole_blocked'].all())

    def test_known_wrong_date_stays_quarantined_when_the_other_candidate_drifts(self):
        source = self.raw.assign(update_flag=[0, 1])
        for status in ('provisional', 'confirmed'):
            with self.subTest(status=status):
                revision = dict(self.entry('move', self.revision, 20230701, bps=2.), status=status,
                                selected=source_row_digest(self.raw.iloc[1].to_dict()))
                for cutoff in (20200901, 20230701):
                    visible, conflicts = self.resolve(source, [revision], cutoff)
                    self.assertTrue(conflicts.empty)
                    self.assertEqual(visible.bps.tolist(), [1.])
                    self.assertFalse(visible.attrs['applied_versions'])
                view = FinancialPIT(FinancialVersions(self.file), None)
                with patch.object(financial_pit, '_read', side_effect=lambda t,p: source if t == 'indicator' else pd.DataFrame()):
                    historical = view.observations('indicator', self.period, 20230701, include_superseded=True)
                self.assertEqual(historical.bps.tolist(), [1.])

    def test_confirmed_move_does_not_remove_the_genuine_original_during_drift(self):
        first, second = map(source_row_digest, self.raw.to_dict('records'))
        lower = self.raw.iloc[[1]].assign(update_flag=0)
        source = version_columns(pd.concat([self.raw, lower], ignore_index=True))
        source[AVAILABLE_FROM] = pd.array([None, None, 20200903], dtype='Int64')
        source[REPLACED_FROM] = pd.array([None, 20200903, None], dtype='Int64')
        for original_operation, revision_status in (('select', 'confirmed'), ('move', 'provisional')):
            with self.subTest(original=original_operation, revision=revision_status):
                original = dict(self.entry(original_operation, self.early, self.early, bps=1.), selected=first)
                revision = dict(self.entry('move', 20230630, 20230701, bps=2.), selected=second, status=revision_status)
                before, _ = self.resolve(source, [original, revision], 20200902)
                self.assertEqual(before.bps.tolist(), [1.])
                drifted, conflicts = self.resolve(source, [original, revision], 20200903)
                self.assertTrue(conflicts.empty)
                self.assertEqual(drifted.bps.tolist(), [1.])
                self.assertEqual(drifted.available_date.tolist(), [self.early])
                self.assertEqual(drifted.published_date.tolist(), [self.early])
                self.assertFalse(drifted.attrs['applied_versions'])

    def test_provisional_move_keeps_existing_row_until_selected_source_is_observed(self):
        revision = dict(self.entry('move', self.revision, 20230701, bps=2.), status='provisional',
                        selected=source_row_digest(self.raw.iloc[1].to_dict()))
        source = version_columns(self.raw)
        source[AVAILABLE_FROM] = pd.array([None, 20230628], dtype='Int64')
        early, conflicts = self.resolve(source, [revision], 20230627)
        self.assertTrue(conflicts.empty)
        self.assertEqual(early.bps.tolist(), [1.])
        pending, _ = self.resolve(source, [revision], self.revision)
        self.assertTrue(pending['_whole_blocked'].all())
        later, conflicts = self.resolve(source, [revision], 20230701)
        self.assertTrue(conflicts.empty)
        self.assertEqual(later.bps.tolist(), [2.])
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: source if t == 'indicator' else pd.DataFrame()):
            self.assertEqual(len(verify_disclosure_boundaries(view)), 1)
            history = view.observations('indicator', self.period, self.revision, include_superseded=True)
            self.assertEqual(history[['available_date', 'bps']].to_numpy().tolist(), [[self.early, 1.]])

    def test_provisional_move_preserves_protection_for_a_later_blank(self):
        source = version_columns(self.raw.assign(bps=[1., float('nan')]))
        source[AVAILABLE_FROM] = pd.array([None, 20230628], dtype='Int64')
        digests = [source_row_digest(row) for row in source.to_dict('records')]
        revision = dict(self.entry('move', self.revision, 20230701), status='provisional',
                        candidates='|'.join(digests), selected=digests[1])
        live, conflicts = self.resolve(source, [revision], 20230701)
        self.assertTrue(conflicts.empty)
        self.assertTrue(live.bps.isna().all())
        self.assertTrue(live['_withdrawn_bps'].all())

    def test_expiring_selection_restores_protection_at_the_revision_boundary(self):
        correction = dict(self.entry('select', self.early, self.early, bps=2.), eligible_until=20230701)
        before, conflicts = self.resolve(self.raw, [correction], self.revision)
        self.assertTrue(conflicts.empty)
        self.assertEqual(before.bps.tolist(), [2.])
        self.assertIn(20230701, FinancialVersions(self.file).events('indicator', (self.period,)))
        after, conflicts = self.resolve(self.raw, [correction], 20230701)
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(after['_whole_blocked'].all())
        newer = self.raw.iloc[[0]].assign(ann_date=20230702, bps=4.)
        after_newer, conflicts = self.resolve(pd.concat([self.raw, newer], ignore_index=True), [correction], 20230702)
        self.assertTrue(conflicts.empty)
        self.assertEqual(after_newer.bps.tolist(), [4.])

    def test_expired_selection_does_not_warn_on_a_late_original_after_restatement(self):
        expiry = 20230701
        correction = dict(self.entry('select', self.early, self.early, bps=2.), eligible_until=expiry)
        late = self.raw.iloc[[0]].assign(ann_date=20200830, bps=3.)
        restated = self.raw.iloc[[0]].assign(ann_date=20230630, bps=4.)
        rows = version_columns(pd.concat([self.raw, late, restated], ignore_index=True))
        rows[AVAILABLE_FROM] = pd.array([None, None, expiry, expiry], dtype='Int64')
        with patch.object(fin.Logger, 'only_once') as notice:
            original, conflicts = self.resolve(rows, [correction], 20230630)
            self.assertTrue(conflicts.empty)
            self.assertEqual(original.bps.tolist(), [2.])
            successor, conflicts = self.resolve(rows, [correction], expiry)
            self.assertTrue(conflicts.empty)
            self.assertEqual(successor.bps.tolist(), [4.])
            notice.assert_not_called()

    def test_expired_selection_still_identifies_the_original_for_a_provisional_move(self):
        expiry = 20200904
        original, moved = map(source_row_digest, self.raw.to_dict('records'))
        correction = dict(self.entry('select', self.early, self.early, bps=1.),
                          selected=original, eligible_until=expiry)
        move = dict(self.entry('move', self.early, 20200908), status='provisional', selected=moved,
                    candidates='|'.join((original, moved, 'f' * 64)))
        selected, conflicts = self.resolve(self.raw, [correction, move], expiry)
        self.assertTrue(conflicts.empty)
        self.assertEqual(selected.bps.tolist(), [1.])

    def test_delayed_provisional_combination_preserves_the_earlier_field_protection(self):
        listing = 20200904
        original, selected = map(source_row_digest, self.raw.to_dict('records'))
        early = dict(self.entry('combine', self.early, self.early), eligible_until=listing,
                     status='provisional', selected=json.dumps({'eps': original}))
        later = dict(self.entry('combine', self.early, listing, bps=2.), status='provisional',
                     fields='eps|bps', selected=json.dumps({'eps': original, 'bps': selected}))
        entries = [early, later]
        before, conflicts = self.resolve(self.raw, entries, 20200903)
        self.assertTrue(conflicts.empty)
        self.assertEqual(before.eps.tolist(), [.1132])
        self.assertTrue(before.bps.isna().all())
        self.assertTrue(before['_withdrawn_bps'].all())

        on_listing, conflicts = self.resolve(self.raw, entries, listing)
        self.assertTrue(conflicts.empty)
        self.assertEqual(on_listing[['eps', 'bps']].to_numpy().tolist(), [[.1132, 2.]])
        self.assertEqual(on_listing.published_date.tolist(), [self.early])
        self.assertEqual(on_listing.available_date.tolist(), [listing])
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t, p: self.raw if t == 'indicator' else pd.DataFrame()):
            self.assertEqual(len(verify_disclosure_boundaries(view)), 2)

        reopened, conflicts = self.resolve(self.raw.assign(bps=[1., 3.]), entries, listing)
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(reopened['_whole_blocked'].all())
        newer = self.raw.iloc[[0]].assign(ann_date=20200902, bps=4.)
        successor, conflicts = self.resolve(pd.concat([self.raw, newer], ignore_index=True), entries, listing)
        self.assertTrue(conflicts.empty)
        self.assertEqual(successor.bps.tolist(), [4.])

    def test_boundary_receipt_distinguishes_declared_and_first_observed_availability(self):
        starts = 20200904
        correction = dict(self.entry('select', self.early, self.early, bps=2.), eligible_from=starts)
        before, _ = self.resolve(self.raw, [correction], 20200903)
        self.assertTrue(before['_whole_blocked'].all())
        active, conflicts = self.resolve(self.raw, [correction], starts)
        self.assertTrue(conflicts.empty)
        self.assertEqual(active.available_date.tolist(), [starts])
        self.assertEqual(active.published_date.tolist(), [self.early])
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: self.raw if t == 'indicator' else pd.DataFrame()):
            receipt, = verify_disclosure_boundaries(view)
        self.assertEqual(receipt['selected_day'], starts)

    def test_expiring_original_replacement_keeps_wrongly_dated_versions_quarantined(self):
        correction = dict(self.entry('replace', self.early, 20200901, eps=.1089), eligible_until=20230701)
        source, _ = self.resolve(self.raw, [correction], self.revision)
        self.assertEqual(source.eps.tolist(), [.1089])
        expired, _ = self.resolve(self.raw, [correction], 20230701)
        self.assertTrue(expired['_whole_blocked'].all())
        self.assertTrue(expired.eps.isna().all())
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: self.raw if t == 'indicator' else pd.DataFrame()):
            history = view.observations('indicator', self.period, 20230701, include_superseded=True)
        self.assertEqual(history[['available_date', 'eps']].to_numpy().tolist(), [[20200901, .1089]])
        newer = self.raw.iloc[[0]].assign(ann_date=20230701)
        newer['eps'] = float('nan')
        replacement, _ = self.resolve(pd.concat([self.raw, newer], ignore_index=True), [correction], 20230701)
        self.assertTrue(replacement.eps.isna().all())
        self.assertTrue(replacement['_withdrawn_eps'].all())

    def test_expiry_verifier_rejects_reappearing_wrongly_dated_source(self):
        correction = dict(self.entry('replace', self.early, 20200901, eps=.1089), eligible_until=20230701)
        same_stamp = self.raw.iloc[[0]].assign(update_flag=0, bps=4.)
        source = version_columns(pd.concat([self.raw, same_stamp], ignore_index=True))
        source[AVAILABLE_FROM] = pd.array([None, None, 20230701], dtype='Int64')
        self.resolve(source, [correction], 20200901)
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: source if t == 'indicator' else pd.DataFrame()):
            with self.assertRaisesRegex(ReplayDifference, 'Quarantined source row.*20230701'):
                verify_disclosure_boundaries(view)

    def test_expired_correction_preserves_original_disclosure_after_vendor_drift(self):
        original_day, expiry, refresh = 20200901, 20230701, 20230703
        correction = dict(self.entry('replace', self.early, original_day, eps=.1089), eligible_until=expiry)
        same_stamp = self.raw.iloc[[0]].assign(update_flag=0, bps=4.)
        source = version_columns(pd.concat([self.raw, same_stamp], ignore_index=True))
        source[AVAILABLE_FROM] = pd.array([None, None, refresh], dtype='Int64')
        source[REPLACED_FROM] = pd.array([refresh, refresh, None], dtype='Int64')
        live, _ = self.resolve(source, [correction], refresh)
        self.assertEqual(live[['available_date', 'bps']].to_numpy().tolist(), [[refresh, 4.]])
        self.assertFalse(live.attrs['applied_versions'])
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: source if t == 'indicator' else pd.DataFrame()):
            historical = view.observations('indicator', self.period, refresh, include_superseded=True)
        self.assertEqual(historical.sort_values('available_date')[['available_date', 'eps']].to_numpy().tolist(),
                         [[original_day, .1089], [refresh, .1132]])

    def test_later_acquisition_of_known_wrong_date_does_not_withdraw_a_blank(self):
        original_day, refresh = 20200901, 20230703
        correction = self.entry('replace', self.early, original_day, eps=.1089)
        source = version_columns(pd.concat([self.raw, self.raw.iloc[[1]]], ignore_index=True))
        source[AVAILABLE_FROM] = pd.array([None, None, refresh], dtype='Int64')
        source[REPLACED_FROM] = pd.array([None, 20230701, None], dtype='Int64')
        live, conflicts = self.resolve(source, [correction], refresh)
        self.assertTrue(conflicts.empty)
        self.assertEqual(live.eps.tolist(), [.1089])
        self.assertTrue(live.bps.isna().all())
        self.assertNotIn('_withdrawn_bps', live)

    def test_previously_quarantined_peer_enters_history_at_its_first_visible_date(self):
        raw = self.raw.assign(bps=[1., float('nan')])
        candidates = list(map(source_row_digest, raw.to_dict('records')))
        revision = dict(self.entry('move', self.revision, 20230701), status='provisional',
                        selected=candidates[1], candidates='|'.join(candidates))
        peer = raw.iloc[[1]].assign(update_flag=0)
        successor = raw.iloc[[1]].assign(ann_date=20230704)
        source = version_columns(pd.concat([raw, peer, successor], ignore_index=True))
        source[AVAILABLE_FROM] = pd.array([None, None, 20230703, None], dtype='Int64')
        source[REPLACED_FROM] = pd.array([None, 20230703, None, None], dtype='Int64')
        visible, _ = self.resolve(source, [revision], 20230703)
        self.assertEqual(visible.bps.tolist(), [1.])
        self.assertEqual(visible.available_date.tolist(), [20230703])
        self.assertEqual(visible.published_date.tolist(), [self.early])
        later, _ = self.resolve(source, [revision], 20230704)
        self.assertTrue(later.bps.isna().all())
        self.assertTrue(later['_withdrawn_bps'].all())
        view = FinancialPIT(FinancialVersions(self.file), None)
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: source if t == 'indicator' else pd.DataFrame()):
            history = view.observations('indicator', self.period, 20230704, include_superseded=True)
        self.assertEqual(history.loc[history.bps.notna(), 'available_date'].tolist(), [20230703])

    def test_late_express_classification_preserves_an_earlier_approved_disclosure(self):
        day, refresh = 20200921, 20230701
        correction = self.entry('replace', self.early, day, eps=.1089)
        express = version_columns(pd.DataFrame([dict(secid=976, ann_date=self.early)]))
        express[AVAILABLE_FROM] = pd.array([refresh], dtype='Int64')
        live, _ = self.resolve(self.raw, [correction], day, auxiliary={'express': express})
        self.assertEqual(live[['available_date', 'eps']].to_numpy().tolist(), [[day, .1089]])
        view = FinancialPIT(FinancialVersions(self.file), None)
        sources = {'indicator': self.raw, 'express': express}
        with patch.object(financial_pit, '_read', side_effect=lambda t,p: sources.get(t, pd.DataFrame())):
            history = view.observations('indicator', self.period, refresh, include_superseded=True)
        self.assertEqual(history[['available_date', 'eps']].to_numpy().tolist(), [[day, .1089]])

    def test_nullable_expiry_is_normalized_and_fractional_dates_are_rejected(self):
        first = dict(self.entry('select', self.early, self.early, bps=2.), eligible_until=20230701)
        later = self.entry('add', self.revision, 20230701)
        selected, _ = self.resolve(self.raw, [first, later], 20230701)
        self.assertEqual(selected.eps.tolist(), [.1132])
        self.assertEqual(str(FinancialVersions(self.file).records.eligible_until.dtype), 'Int64')
        with self.assertRaisesRegex(ValueError, 'Invalid financial version expiry dates'):
            self.resolve(self.raw, [dict(first, eligible_until=20230701.5), later], 20230701)

    def test_attempt_to_change_payload_without_new_evidence_is_rejected(self):
        edited = self.entry('select', self.early, self.early, eps=12345., bps=2.)
        with self.assertRaisesRegex(ValueError, 'payload differs'):
            self.resolve(self.raw, [edited], self.early)

    def test_same_date_supersession_uses_actual_acquisition(self):
        first = self.raw.iloc[[0]].assign(eps=1.)
        revision = first.assign(eps=2.)
        observed = pd.Timestamp('2023-06-30T05:00:00Z')
        with daily_financial_download(20230630):
            versioned = record_snapshot('indicator', first, revision, observed)
        assert versioned is not None
        before, _ = self.resolve(versioned.rows, [], 20230629)
        after, _ = self.resolve(versioned.rows, [], 20230630)
        self.assertEqual(before.eps.tolist(), [1.])
        self.assertEqual(after.eps.tolist(), [2.])

    def test_adding_a_peer_does_not_supersede_a_still_live_candidate(self):
        first = self.raw.iloc[[0]]
        fetched = pd.concat([first, first.assign(eps=2.)], ignore_index=True)
        result = record_snapshot('indicator', first, fetched, pd.Timestamp('2023-06-30T01:00:00Z'))
        assert result is not None
        before, _ = self.resolve(result.rows, [], 20230630)
        after, peers = self.resolve(result.rows, [], 20230701)
        self.assertEqual(before.eps.tolist(), [.1132])
        self.assertTrue(after.eps.isna().all())
        self.assertEqual(len(peers), 2)

    def test_later_blank_retains_its_protection(self):
        first = self.raw.iloc[[0]]
        restated = first.assign(ann_date=20230630, eps=None)
        chosen, _ = self.resolve(pd.concat([first, restated], ignore_index=True), [], 20230630)
        self.assertTrue(chosen.eps.isna().all())
        self.assertTrue(chosen['_withdrawn_eps'].all())

    def test_later_statement_wins_on_legacy_fields_first_eligible_day(self):
        from src.proj import PATH

        supplements = FinancialSupplements(PATH.resource / 'default_data' / 'supplement' / 'financial',
                                            {'income': 'f_ann_date', 'cashflow': 'f_ann_date',
                                             'balance': 'f_ann_date', 'indicator': 'ann_date'})
        pd.DataFrame(columns=list(self.entry('select', self.early, self.early))).to_feather(self.file)
        view = FinancialPIT(FinancialVersions(self.file), supplements)
        key = 301313, 20210930
        original = dict(secid=key[0], ts_code='301313.SZ', end_date=key[1], f_ann_date=20211213,
                        report_type='1', comp_type='1', update_flag=1, ebit=11., ebitda=22.)
        revised = original | dict(f_ann_date=20211214, ebit=88888888., ebitda=88999999.)
        for source, expected in [([], (49053425.20, 60849561.76)), ([original], (49053425.20, 60849561.76)),
                                 ([original, revised], (88888888., 88999999.))]:
            with patch.object(financial_pit, '_read', side_effect=lambda table, p: (
                    pd.DataFrame(source) if table == 'income' and p == key[1] else pd.DataFrame())):
                for general in (False, True):
                    for day in (20211214, 20211215):
                        values, _ = view.statement('income', key[1], day, general_only=general)
                        if not source and general:
                            self.assertNotIn(key, values.index)
                            continue
                        self.assertEqual((values.at[key, 'ebit'], values.at[key, 'ebitda']), expected)

    def test_financial_template_exclusion_applies_to_legacy_field_evidence(self):
        day, later = 20201218, 20201222
        key = 976, self.period
        ordinary = dict(secid=key[0], end_date=key[1], ts_code='000976.SZ', f_ann_date=day,
                        report_type='1', comp_type='1', update_flag=1, ebit=10., ebitda=11.)
        financial = ordinary | dict(comp_type='2', ebit=20., ebitda=21.)
        peer = ordinary | dict(secid=977, ts_code='000977.SZ')
        succeeding = ordinary | dict(f_ann_date=later, ebit=30., ebitda=None)
        digest = source_row_digest(financial)
        entry = self.entry('combine', 20201214, day) | {
            'table': 'income', 'vendor_date': day, 'fields': 'comp_type|ebit',
            'candidates': '|'.join(sorted((digest, source_row_digest(ordinary)))),
            'selected': json.dumps({'comp_type': digest, 'ebit': digest}),
            'exclude_general': True,
        }
        for name in ('eps', 'bps', 'ann_date'):
            entry.pop(name)
        payload = {name: val for name, val in financial.items() if name != 'ebitda'}
        pd.DataFrame([payload | entry]).to_feather(self.file)
        directory = self.file.parent / 'income'
        directory.mkdir()
        legacy = {'scope': {'secid': key[0], 'end_date': key[1], 'ann_date': later},
                  'published_at': '2020-12-14', 'source': 'test filing',
                  'fields': {'ebitda': {'value': 999.}}}
        (directory / '976.json').write_text(json.dumps({'filings': [legacy]}), encoding='utf-8')
        view = FinancialPIT(FinancialVersions(self.file),
                            FinancialSupplements(self.file.parent, {'income': 'f_ann_date'}))
        for additions, retained in (([peer], False), ([peer, succeeding], True)):
            raw = pd.DataFrame([ordinary, financial, *additions])
            with patch.object(financial_pit, '_read', side_effect=lambda table, _p: (
                    raw if table == 'income' else pd.DataFrame())):
                before, _ = view.statement('income', self.period, day, general_only=True)
                standard, _ = view.statement('income', self.period, day)
                general, conflicts = view.statement('income', self.period, later, general_only=True)
            self.assertNotIn(key, before.index)
            self.assertEqual(standard.at[key, 'comp_type'], '2')
            self.assertTrue(pd.isna(standard.at[key, 'ebitda']))
            self.assertTrue(conflicts.empty)
            self.assertIn((977, self.period), general.index)
            if retained:
                self.assertEqual(general.at[key, 'ebit'], 30.)
                self.assertTrue(pd.isna(general.at[key, 'ebitda']))
            else:
                self.assertNotIn(key, general.index)

    def test_legacy_withdrawal_only_masks_an_individual_column(self):
        from src.proj import PATH

        supplements = FinancialSupplements(PATH.resource / 'default_data' / 'supplement' / 'financial',
                                            {'income':'f_ann_date','cashflow':'f_ann_date','balance':'f_ann_date',
                                             'indicator':'ann_date'})
        raw = pd.DataFrame([dict(secid=600927, ts_code='600927.SH', end_date=20250930, f_ann_date=20251029,
                                 report_type='1', comp_type='1', update_flag=1, inventories=7., total_assets=100.)])
        pd.DataFrame(columns=list(self.entry('select', self.early, self.early))).to_feather(self.file)
        view = FinancialPIT(FinancialVersions(self.file), supplements)
        with patch.object(financial_pit, '_read', side_effect=lambda table, p: (
                raw if table == 'balance' and p == 20250930 else pd.DataFrame())):
            before, _ = view.statement('balance', 20250930, 20251206)
            outcome, _ = view.statement('balance', 20250930, 20251207)
        self.assertEqual(before.loc[(600927, 20250930), 'inventories'], 1500430000.24)
        self.assertEqual(before.loc[(600927, 20250930), 'total_assets'], 100.)
        self.assertEqual(outcome.loc[(600927, 20250930), 'oth_assets'], 1615080417.65)
        self.assertEqual(outcome.loc[(600927, 20250930), 'total_assets'], 100.)
        self.assertTrue(pd.isna(outcome.loc[(600927, 20250930), 'inventories']))

    def test_rejected_vendor_candidate_keeps_earlier_verified_field(self):
        from src.proj import PATH

        supplements = FinancialSupplements(PATH.resource / 'default_data' / 'supplement' / 'financial',
                                            {'income':'f_ann_date','cashflow':'f_ann_date','balance':'f_ann_date',
                                             'indicator':'ann_date'})
        raw = pd.DataFrame([dict(secid=920809, ts_code='920809.BJ', end_date=20220930, ann_date=20231028,
                                 update_flag=1, assets_to_eqt=8.)])
        pd.DataFrame(columns=list(self.entry('select', self.early, self.early))).to_feather(self.file)
        view = FinancialPIT(FinancialVersions(self.file), supplements)
        with patch.object(financial_pit, '_read', side_effect=lambda table, p: (
                raw if table == 'indicator' and p == 20220930 else pd.DataFrame())):
            outcome, _ = view.statement('indicator', 20220930, 20231028)
        self.assertEqual(outcome.loc[(920809, 20220930), 'assets_to_eqt'], 2.4445)

    def test_late_original_cannot_override_known_restatement(self):
        revision = self.raw.iloc[[0]].assign(ann_date=20230630, f_ann_date=20230630, report_type='1', eps=2.)
        original = revision.assign(ann_date=20200831, f_ann_date=20200831, report_type='5', eps=1.)
        versioned = record_snapshot('income', revision, pd.concat([revision, original], ignore_index=True),
                                    pd.Timestamp('2023-07-02T01:00:00Z'))
        assert versioned is not None
        after, _ = self.resolve(versioned.rows, [], 20230703, table='income')
        self.assertEqual(after.eps.tolist(), [2.])

    def test_cash_flow_aligns_same_publication_across_different_download_days(self):
        raw = self.raw.iloc[[0]].assign(f_ann_date=20200831, report_type='1', comp_type='1')
        income = raw.assign(total_profit=100., income_tax=25., fin_exp_int_exp=20.)
        cash = raw.assign(n_cashflow_act=100., c_pay_acq_const_fiolta=10.)
        sources = dict(income=version_columns(income), cashflow=version_columns(cash))
        sources['income'][AVAILABLE_FROM] = pd.Series([20200902], dtype='Int64')
        sources['cashflow'][AVAILABLE_FROM] = pd.Series([20200903], dtype='Int64')
        pd.DataFrame(columns=list(self.entry('select', self.early, self.early))).to_feather(self.file)
        view = FinancialPIT(FinancialVersions(self.file), None)
        with (patch.object(fin, '_reviewed_pit', return_value=view),
              patch.object(financial_pit, '_read', side_effect=lambda table, period: sources.get(table, pd.DataFrame()))):
            too_early = fin._free_cash_period(self.period, 20200902)
            aligned = fin._free_cash_period(self.period, 20200903)
        self.assertTrue(too_early.fcff.isna().all())
        self.assertEqual(aligned.fcff.tolist(), [85.])

    def test_formal_statement_rejects_impossible_and_preliminary_dates(self):
        data = self.raw.iloc[[0, 0, 0]].reset_index(drop=True)
        raw = data.assign(ann_date=[20200422, 20200715, self.early], eps=[9., 8., 1.])
        auxiliary = {
            'disclosure': data.iloc[[0]].assign(actual_date=self.early),
            'express': data.iloc[[0]].assign(ann_date=20200715),
        }
        before, _ = self.resolve(raw, [], 20200715, auxiliary=auxiliary)
        official, _ = self.resolve(raw, [], self.early, auxiliary=auxiliary)
        self.assertTrue(before.empty)
        self.assertEqual(official.eps.tolist(), [1.])

    def test_opt_in_without_an_isolated_generation_fails(self):
        with patch.dict('os.environ', {'LEARNDL_FINANCIAL_VERSION_POLICY': 'reviewed'}):
            with self.assertRaisesRegex(RuntimeError, 'isolated replay'):
                active_financial_versions()

    def test_2006_proxy_keeps_legacy_cutoff_without_claiming_a_publication_date(self):
        rows = pd.DataFrame(dict(ann_date=[20080615, 20260825], f_ann_date=[20070315, 20260826]))
        output = canonical_dates(rows, 'f_ann_date', periods=pd.Series([20061231, 20260630]))
        self.assertEqual(output.available_date.tolist(), [20070315, 20260826])
        self.assertTrue(pd.isna(output.published_date.iloc[0]))
        self.assertEqual(output.date_quality.tolist(), ['historical_restatement_proxy', 'vendor'])
