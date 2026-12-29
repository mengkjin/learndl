"""Exercise the lossless vendor comparison and the shared daily evidence path."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import polars as pl

from src.data.download.tushare.basic import financial, financial_history as history, financial_store as store
from src.data.download.tushare.basic.financial_candidates import candidate_changes
from src.proj import DB, Proj
from src.proj.db import Save
from src.proj.db.io.vendor_versions import observed_rows

__all__ = []


def _sample() -> pd.DataFrame:
    return pd.DataFrame(dict(
        ts_code=['000001.SZ', '000001.SZ', '000002.SZ', '000003.SZ'], secid=[1, 1, 2, 3],
        end_date='20250331', f_ann_date='20250420', ann_date='20250419', report_type='1',
        comp_type='1', update_flag='1', ebit=[1., 2., 3., 4.], ebitda=[2., None, 5., 6.],
    ))


class FinancialDeltaTest(unittest.TestCase):
    def test_verified_occurrences_and_numeric_precision(self):
        prior = _sample().assign(counter=[2**53, 2**53, 2**53, 2**53])
        prior = pd.concat([prior, prior.iloc[[1]]])
        after = prior.iloc[[3, 1, 0, 2]].copy()
        after.loc[3, 'ebit'] = np.nextafter(4., 5.)
        after.loc[2, 'counter'] = 2**53 + 1
        delta = store.vendor_delta(prior, after)
        self.assertTrue(delta.verified)
        pd.testing.assert_frame_equal(delta.removed, prior.iloc[[2, 3, 4]])
        pd.testing.assert_frame_equal(delta.added, after.iloc[[0, 3]])
        same = store.vendor_delta(prior, prior.iloc[::-1])
        self.assertTrue(same.removed.empty and same.added.empty)

    def test_lossy_conversion_and_hash_collision_fall_back(self):
        prior = _sample()
        # Constant hash makes all four pairs appear equal until value verification.
        with patch.object(pl.DataFrame, 'hash_rows', return_value=pl.Series([7] * 4)):
            delta = store.vendor_delta(prior, prior.assign(ebit=prior.ebit + 1))
        self.assertFalse(delta.verified)
        self.assertEqual((len(delta.removed), len(delta.added)), (4, 4))
        types = store.vendor_delta(prior, prior.assign(ebit=prior.ebit.astype(int)))
        self.assertFalse(types.verified)
        self.assertTrue(types.removed.empty and types.added.empty)
        signed = store.vendor_delta(prior.assign(ebit=-0.), prior.assign(ebit=0.))
        self.assertEqual((len(signed.removed), len(signed.added)), (4, 4))
        new_field = store.vendor_delta(prior, prior.assign(new_field=None))
        self.assertEqual((len(new_field.removed), len(new_field.added)), (4, 4))

    def test_normalized_identifier_and_changed_local_mapping(self):
        prior = _sample()
        after = prior.assign(secid=[5, 5, 2, 3], ebit=[1., 2., 3., 7.])
        delta = store.vendor_delta(prior, after)
        self.assertFalse(delta.verified)
        self.assertEqual([len(frame) for frame in delta.affected(prior, after)], [4, 4])
        literal = prior.assign(report_type='1.0')
        update = store.record_snapshot('income', literal, after.assign(report_type=1), pd.Timestamp.now(tz='UTC'))
        assert update is not None
        self.assertIsNone(update.delta)

    def test_inactive_observations_do_not_shift_evidence(self):
        prior = _sample()
        after = prior.assign(ebit=[11., 12., 3., 4.])
        first = store.record_snapshot('income', prior, after, pd.Timestamp.now(tz='UTC'))
        assert first is not None
        prior = observed_rows(first.rows)
        latest = after.assign(ebit=[11., 18., 3., 4.])
        second = store.record_snapshot('income', first.rows, latest, pd.Timestamp.now(tz='UTC'))
        assert second is not None and second.delta is not None
        self.assertTrue(second.delta.verified)
        self.assertEqual(second.delta.removed.ebit.tolist(), [12.])
        self.assertEqual(second.delta.added.ebit.tolist(), [18.])
        full = candidate_changes('income', prior, latest)
        scoped = candidate_changes('income', *second.delta.affected(prior, latest))
        self.assertEqual(full[0], scoped[0])
        for left, right in zip(full[1:], scoped[1:], strict=True):
            pd.testing.assert_frame_equal(left, right)

    def test_publication_compares_once_and_retries_from_staged_issuer_peers(self):
        prior = _sample()
        latest = prior.assign(ebit=[1., 9., 3., 4.])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'sample.feather'
            Save.df(prior, path)
            scan = Mock(return_value=(None, True))
            with (patch.object(history, '_root', return_value=root),
                  patch.object(DB, 'DBPath') as db,
                  patch.object(DB, 'load', return_value=pd.DataFrame()),
                  patch.object(DB, 'save', return_value=True),
                  patch.object(Proj.email_attachments, 'append') as attach,
                  patch.object(store, '_match_rows', wraps=store._match_rows) as compare):
                db.return_value.path_exact.return_value = path
                with (patch.object(history, '_revision_details', side_effect=ValueError('retry')),
                      history.daily_revision_report(20250421, scan=scan)):
                    self.assertTrue(financial.publish_period('income', 20250331, latest))
                attach.assert_not_called()
                scan.assert_called_once_with(20250421, {('income', 20250331): {1}})
                pending, = (root / 'daily' / 'pending').glob('*.zip')
                with ZipFile(pending) as queued:
                    self.assertEqual(pd.read_feather(queued.open('before.feather')).secid.tolist(), [1, 1])
                with history.daily_revision_report(20250422, scan=scan):
                    pass
                compare.assert_called_once()
                scan.assert_called_once()
                with ZipFile(attach.call_args.args[0]) as bundle:
                    entry, = json.loads(bundle.read('manifest.json'))
                    self.assertNotIn('changed_keys', entry)
                    self.assertEqual(entry['groups'][0]['fields'], ['ebit'])
                    for label, frame in (('before', prior), ('after', latest)):
                        pd.testing.assert_frame_equal(pd.read_feather(bundle.open(f'001-{label}.feather')),
                                                      frame.iloc[:2])

    def test_reappearance_and_withdrawal_survive_key_serialization_failure(self):
        known = _sample()
        prior = known.iloc[:3]
        latest = known.iloc[[0, 1, 3]]
        delta = store.vendor_delta(prior, latest)
        self.assertTrue(delta.verified)
        with (TemporaryDirectory() as temp, patch.object(history, '_root', return_value=Path(temp)),
              patch.object(Proj.email_attachments, 'append') as attach):
            for failed in (False, True):
                with history.daily_revision_report(20250422):
                    receipt = history.preserve_change('income', 20250331, prior, latest,
                                                      source='audit', cutoff=20250422, delta=delta)
                    with patch.object(history, '_changed_keys',
                                      side_effect=ValueError('keys') if failed else history._changed_keys):
                        history.report_revision(receipt, 'income', prior, latest,
                                                status='pending', history=known, delta=delta)
                with ZipFile(attach.call_args.args[0]) as bundle:
                    entries = json.loads(bundle.read('manifest.json'))
                    self.assertEqual(len(entries), 2 if failed else 1)
                    for entry in entries:
                        groups = {g['key'][0]: g['change'] for g in entry['groups']}
                        self.assertEqual(groups, {'2': 'disappeared', '3': 'reappeared'})
