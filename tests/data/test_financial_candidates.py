"""Verify raw candidate diagnostics, durable evidence and untouched report rows."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import pandas as pd

from src.data.download.tushare.basic import financial, financial_history as history
from src.data.download.tushare.basic.financial_candidates import candidate_changes
from src.proj import DB, PATH, Proj
from src.proj.db import Load, Save
from src.proj.db.io.vendor_versions import observed_rows

__all__ = []


class CandidateTest(unittest.TestCase):
    def test_daily_package_includes_nonfirst_rows_with_full_prior_and_current_evidence(self):
        prior = self.first.iloc[[0]].copy()
        after = prior.assign(ann_date='20180322', eps=4.)
        first = after.assign(secid=999, ts_code='000999.SZ')
        updated = pd.concat([prior, after, first], ignore_index=True)
        with patch.object(Proj.email_attachments, 'append') as attach:
            with history.daily_revision_report(20180322):
                receipt = history.preserve_change('indicator', 20171231, prior, updated,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'indicator', prior, updated, status='published')
            path = attach.call_args.args[0]
        with ZipFile(path) as bundle:
            payload = pd.read_json(bundle.open('manifest.json')).iloc[0]
            self.assertEqual(payload.status, 'published')
            current = pd.read_feather(bundle.open('001-after.feather'))
            self.assertEqual(current.secid.tolist(), [prior.secid.iloc[0]] * 2)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(history, '_root', return_value=self.root))
        self.first = pd.DataFrame([dict(secid=300853, ts_code='300853.SZ', ann_date='20180222',
                                        f_ann_date='20180222', end_date='20151231', update_flag='1',
                                        comp_type='1', report_type='1', ebit=19., ebitda=23.)])
        self.second = self.first.assign(ann_date='20160407', ebit=16., ebitda=float('nan'))
        self.both = pd.concat([self.first, self.second], ignore_index=True)

    def test_top_priority_only_and_no_merging_actual_filing_days(self):
        for other in (self.second.assign(update_flag='0'), self.second.assign(f_ann_date='20160407'),
                      self.second.assign(secid=-1)):
            changes, _, _ = candidate_changes('income', self.first, pd.concat([self.first, other]))
            self.assertFalse(changes)
        initial, _, _ = candidate_changes('income', pd.DataFrame(), self.both)
        self.assertEqual(initial[0]['added'], ['ebit', 'ebitda'])
        self.assertEqual(initial[0]['null_and_value'], ['ebitda'])
        self.assertEqual(initial[0]['multiple_values'], ['ebit'])
        self.assertEqual(initial[0]['available_date'], 20180222)
        self.assertEqual(initial[0]['sources'], {'ann_date': ['20160407', '20180222']})

    def test_reordering_duplicates_changed_pairs_and_disappearing_ties(self):
        changes, _, _ = candidate_changes('income', self.both, self.both.iloc[::-1])
        self.assertEqual(changes, [])
        duplicate = pd.concat([self.both, self.second])
        changes, _, _ = candidate_changes('income', self.both, duplicate)
        self.assertEqual(changes[0]['duplicates'], 1)
        self.assertFalse(changes[0]['changed'])
        for changed in (self.both.assign(ebit=[16., 19.]), self.both.assign(ebitda=[float('nan'), 23.])):
            changes, _, _ = candidate_changes('income', self.both, changed)
            self.assertEqual(changes[0]['changed'], ['ebit', 'ebitda'])
        changes, _, _ = candidate_changes('income', self.both, self.first)
        self.assertEqual(changes[0]['disappeared'], ['ebit', 'ebitda'])
        self.assertEqual(changes[0]['added'], [])

    def test_blank_substitution_is_recorded_without_inferring_withdrawal(self):
        changes, prior, current = candidate_changes('income', self.first, self.first.assign(ebit=float('nan')))
        self.assertEqual(changes[0]['became_null'], ['ebit'])
        self.assertFalse(changes[0]['added'])
        self.assertEqual(prior.ebit.iloc[0], 19.)
        self.assertTrue(current.ebit.isna().all())

    def test_source_change_and_indicator_key(self):
        prior = self.first.assign(ts_code='834682.BJ', secid=920682, comp_type='2')
        new = prior.assign(ts_code='920682.BJ', comp_type='7')
        changes, _, _ = candidate_changes('balance', prior, new)
        self.assertEqual(changes[0]['sources'], {'ts_code': ['920682.BJ'], 'comp_type': ['7']})
        indicator = pd.concat([prior, new.assign(roic=0.0)]).drop(columns='f_ann_date')
        changes, _, _ = candidate_changes('indicator', prior, indicator)
        self.assertEqual(changes[0]['added'], ['roic'])
        self.assertEqual(changes[0]['null_and_value'], ['roic'])

    def test_delta_archives_the_unchanged_peer_before_publishing(self):
        path = self.root / 'input.feather'
        Save.df(self.first, path)
        table = Mock()
        table.path_exact.return_value = path
        with (patch.object(DB, 'DBPath', return_value=table), patch.object(DB, 'load', return_value=pd.DataFrame()),
              patch.object(DB, 'save', return_value=True) as save, patch.object(history.Logger, 'warning') as warning):
            with patch.object(history, 'Save') as fail:
                fail.df.return_value = False
                with self.assertRaises(OSError):
                    financial.publish_period('income', 20151231, self.both)
                save.assert_not_called()
            self.assertTrue(financial.publish_period('income', 20151231, self.both))
            pd.testing.assert_frame_equal(observed_rows(save.call_args.args[0]), self.both.reset_index(drop=True))
            warning.assert_called_once()
        receipt, = (self.root / 'versions').rglob('*.json')
        result = PATH.read_json(receipt)
        self.assertEqual((result['removed'], result['added']), (0, 1))
        self.assertEqual(result['candidate_changes'][0]['secid'], 300853)
        previous = Load.df(receipt.parent / 'candidates_before.feather')
        latest = Load.df(receipt.parent / 'candidates_after.feather')
        self.assertEqual(previous.ebit.tolist(), [19.])
        self.assertEqual(latest.ebit.tolist(), [19., 16.])

    def test_repeated_pending_delta_retains_observations_without_repeating_precheck(self):
        with patch.object(history.Logger, 'warning') as warning:
            for _ in range(2):
                history.preserve_change('income', 20151231, self.first, self.both, source='pending', cutoff=20261225)
            warning.assert_called_once()
            self.assertEqual(len(list(self.root.rglob('*.json'))), 2)
            # Identical added rows with different unchanged peers need distinct archives.
            prior = self.first.assign(ebit=99.)
            history.preserve_change('income', 20151231, prior, pd.concat([prior, self.second]),
                                    source='pending', cutoff=20261225)
            self.assertEqual(warning.call_count, 2)
            self.assertEqual(len(list(self.root.rglob('candidates_before.feather'))), 2)
