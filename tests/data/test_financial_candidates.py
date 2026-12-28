"""Verify raw candidate diagnostics, durable evidence and untouched report rows."""
from __future__ import annotations

from hashlib import sha256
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
    def _daily_report(self, day):
        return history.daily_revision_report(
            day, notification_id=str(day), retained=lambda run, digest: (run, digest) in self.retained,
        )

    def _retain(self, day, path):
        self.retained.add((str(day), sha256(path.read_bytes()).hexdigest()))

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

    def test_daily_package_keeps_multiple_changed_rows_per_issuer(self):
        first = self.first.drop(columns=['report_type', 'f_ann_date'])
        other = first.assign(secid=600354, ts_code='600354.SH')
        prior = pd.concat([first, other], ignore_index=True)
        updated = pd.concat([first.assign(ebit=20.), other.assign(ebit=21.),
                             first.assign(ann_date='20180320', ebit=22.)], ignore_index=True)
        with patch.object(Proj.email_attachments, 'append') as attach:
            with history.daily_revision_report(20180322):
                receipt = history.preserve_change('indicator', 20151231, prior, updated,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'indicator', prior, updated, status='published')
            path = attach.call_args.args[0]
        with ZipFile(path) as bundle:
            payload = pd.read_json(bundle.open('manifest.json')).iloc[0]
            self.assertEqual({tuple(group['key']): group['after_rows'] for group in payload.groups},
                             {('300853',): 2, ('600354',): 1})
            pd.testing.assert_frame_equal(pd.read_feather(bundle.open('001-before.feather')), prior)
            pd.testing.assert_frame_equal(pd.read_feather(bundle.open('001-after.feather')), updated)

    def test_failed_revision_is_retried_without_dropping_healthy_entries(self):
        rendering = history._revision_details

        def fail_one(table, *args):
            if table == 'indicator':
                raise ValueError('failed to render indicator')
            return rendering(table, *args)

        with patch.object(Proj.email_attachments, 'append') as attach:
            with patch.object(history, '_revision_details', side_effect=fail_one):
                with self._daily_report(20180322):
                    for table, status in (('indicator', 'pending'), ('income', 'published')):
                        receipt = history.preserve_change(table, 20151231, self.first, self.both,
                                                          source='versions', cutoff=20180322)
                        history.report_revision(receipt, table, self.first, self.both, status=status)
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).table.tolist(), ['income'])
            self.assertEqual(len(list((self.root / 'daily' / 'pending').glob('*.zip'))), 2)
            self._retain(20180322, attach.call_args.args[0])
            with self._daily_report(20180323):
                pass
            with ZipFile(attach.call_args.args[0]) as bundle:
                payload = pd.read_json(bundle.open('manifest.json')).iloc[0]
                self.assertEqual((payload.table, payload.status, payload.observed),
                                 ('indicator', 'pending', 20180322))
                pd.testing.assert_frame_equal(pd.read_feather(bundle.open('001-after.feather')), self.both)
            self._retain(20180323, attach.call_args.args[0])
            with self._daily_report(20180324):
                pass
            self.assertEqual(attach.call_count, 2)

    def test_failed_attachment_keeps_entries_for_the_next_daily_report(self):
        with patch.object(Proj.email_attachments, 'append', side_effect=OSError('attachment unavailable')) as attach:
            with self._daily_report(20180322):
                receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
            self.assertEqual(len(list((self.root / 'daily' / 'pending').glob('*.zip'))), 1)
            attach.side_effect = None
            with self._daily_report(20180323):
                pass
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).receipt.tolist(), [str(receipt)])
            self.assertEqual(attach.call_args.kwargs['filename'], 'financial-revisions-20180323.zip')
            self._retain(20180323, attach.call_args.args[0])
            with self._daily_report(20180324):
                pass
            self.assertFalse(list((self.root / 'daily' / 'pending').glob('*.zip')))
            self.assertEqual(attach.call_count, 2)

    def test_transient_queue_write_failure_is_retried_at_report_close(self):
        with patch.object(Proj.email_attachments, 'append') as attach:
            with self._daily_report(20180322):
                receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180322)
                with patch.object(history, 'atomic_bytes', side_effect=OSError('temporarily unavailable')):
                    history.report_revision(receipt, 'income', self.first, self.both, status='published')
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).receipt.tolist(), [str(receipt)])

    def test_cleanup_failure_does_not_resend_registered_entries(self):
        unlink = Path.unlink
        with patch.object(Proj.email_attachments, 'append') as attach:
            with self._daily_report(20180322):
                for table in ('income', 'indicator'):
                    receipt = history.preserve_change(table, 20151231, self.first, self.both,
                                                      source='versions', cutoff=20180322)
                    history.report_revision(receipt, table, self.first, self.both, status='published')
                assert receipt is not None
                pending_dir = self.root / 'daily' / 'pending'
                blocked, = pending_dir.glob(f'{receipt.stem}-*.zip')

                def fail_one(path, *args, **kwargs):
                    if path == blocked:
                        raise OSError('cleanup unavailable')
                    return unlink(path, *args, **kwargs)

            self._retain(20180322, attach.call_args.args[0])
            with patch.object(Path, 'unlink', fail_one):
                for day in (20180323, 20180324):
                    with self._daily_report(day):
                        pass
                self.assertEqual(list(pending_dir.glob('*.zip')), [blocked])
            attach.assert_called_once()
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(set(pd.read_json(bundle.open('manifest.json')).table), {'income', 'indicator'})

    def test_registered_attachment_is_retried_without_a_durable_notification(self):
        with patch.object(Proj.email_attachments, 'append') as attach:
            with self._daily_report(20180322):
                receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
            with self._daily_report(20180323):
                pass
            self.assertEqual(attach.call_count, 2)
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).receipt.tolist(), [str(receipt)])

    def test_report_serialization_failure_is_independent_of_snapshot_staging(self):
        with patch.object(Proj.email_attachments, 'append') as attach:
            with patch.object(history, '_feather_bytes', side_effect=OSError('report serialization unavailable')):
                with self._daily_report(20180322):
                    receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                      source='versions', cutoff=20180322)
                    history.report_revision(receipt, 'income', self.first, self.both, status='published')
            attach.assert_not_called()
            with self._daily_report(20180323):
                pass
            attach.assert_called_once()

    def test_blocked_primary_uses_fallback_queue(self):
        directory = self.root / 'daily'
        directory.mkdir()
        (directory / 'pending').touch()
        with patch.object(Proj.email_attachments, 'append') as attach:
            with self._daily_report(20180322):
                receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
            self.assertEqual(len(list((directory / 'pending-fallback').glob('*.zip'))), 1)
            attach.assert_called_once()

    def test_unreadable_primary_retains_inputs_across_reports(self):
        directory = self.root / 'daily' / 'pending'
        is_file = Path.is_file
        atomic_bytes = history.atomic_bytes
        save = history.Save.df

        def inaccessible(path):
            if path.parent == directory:
                raise PermissionError('primary is inaccessible')
            return is_file(path)

        def cannot_stage(path, data, **kwargs):
            if path.parent == directory:
                raise PermissionError('primary is inaccessible')
            return atomic_bytes(path, data, **kwargs)

        def cannot_save_in_daily(rows, path, **kwargs):
            if path.is_relative_to(directory.parent):
                raise PermissionError('daily queues are inaccessible')
            return save(rows, path, **kwargs)

        with patch.object(Proj.email_attachments, 'append', side_effect=OSError('attachment unavailable')) as attach:
            with (patch.object(Path, 'is_file', inaccessible), patch.object(history, 'atomic_bytes', cannot_stage),
                  patch.object(history.Save, 'df', cannot_save_in_daily)):
                with self._daily_report(20180322):
                    receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                      source='versions', cutoff=20180322)
                    history.report_revision(receipt, 'income', self.first, self.both, status='published')
            self.assertEqual(len(list((self.root / 'report-evidence').glob('*/receipt.json'))), 1)
            attach.side_effect = None
            with self._daily_report(20180323):
                pass
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).receipt.tolist(), [str(receipt)])

    def test_damaged_previous_notification_does_not_block_other_entries(self):
        with patch.object(Proj.email_attachments, 'append') as attach:
            with self._daily_report(20180322):
                receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
            with history.daily_revision_report(20180323, notification_id='healthy',
                                               retained=Mock(side_effect=ValueError('damaged mail'))):
                receipt = history.preserve_change('indicator', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180323)
                history.report_revision(receipt, 'indicator', self.first, self.both, status='pending')
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).table.tolist(), ['indicator'])
            pending = self.root / 'daily' / 'pending'
            self.assertEqual(len(list(pending.glob('*.zip'))), 2)

    def test_corrupt_handoff_file_leaves_other_revisions_eligible(self):
        with patch.object(Proj.email_attachments, 'append') as attach:
            with self._daily_report(20180322):
                receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180322)
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
            handoff, = (self.root / 'daily' / 'mail-handoffs').glob('*.json')
            handoff.write_text('{broken')
            with self._daily_report(20180323):
                receipt = history.preserve_change('indicator', 20151231, self.first, self.both,
                                                  source='versions', cutoff=20180323)
                history.report_revision(receipt, 'indicator', self.first, self.both, status='pending')
            with ZipFile(attach.call_args.args[0]) as bundle:
                self.assertEqual(pd.read_json(bundle.open('manifest.json')).table.tolist(), ['indicator'])
            self.assertEqual(handoff.read_text(), '{broken')

    def test_exhausted_staging_reports_the_original_receipt_for_recovery(self):
        receipt = history.preserve_change('income', 20151231, self.first, self.both,
                                          source='versions', cutoff=20180322)
        with (patch.object(history.Logger, 'conclude') as conclude,
              patch.object(history, 'atomic_bytes', side_effect=OSError('primary unavailable')),
              patch.object(history.Save, 'df', return_value=False)):
            with self._daily_report(20180322):
                history.report_revision(receipt, 'income', self.first, self.both, status='published')
                conclude.assert_not_called()
            conclude.assert_called_once()
            self.assertEqual(conclude.call_args.kwargs['level'], 'error')
            self.assertIn(str(receipt), conclude.call_args.args[0])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(history, '_root', return_value=self.root))
        self.retained: set[tuple[str, str]] = set()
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
