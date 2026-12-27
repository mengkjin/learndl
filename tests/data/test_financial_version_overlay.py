"""Exercise whole-row selection and availability of supported financial versions."""
from __future__ import annotations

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
from src.data.loader.financial_versions import FinancialVersions, active_financial_versions, canonical_dates, source_row_digest
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, version_columns

__all__ = []


class FinancialVersionOverlayTest(unittest.TestCase):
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
            outcome, _ = view.statement('balance', 20250930, 20251206)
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
