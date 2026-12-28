"""Exercise financial versions, daily availability, and resumable Feather migration."""
from __future__ import annotations

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import polars as pl

from src.data.download.tushare.basic.financial_store import daily_financial_download, record_snapshot
from src.ops.version_patch import Context
from src.proj.db.io.vendor_versions import (
    AVAILABLE_FROM, DOWNLOADED_AT, OBSERVED_UNTIL, REPLACED_FROM, legacy_rows, legacy_rows_pl, observed_rows,
)

__all__ = []


def _period() -> pd.DataFrame:
    return pd.DataFrame(dict(ts_code=['000001.SZ', '000002.SZ'], secid=[1, 2],
                             end_date='20251231', ann_date='20260410', eps=[1., 2.]))


def _when(day: int) -> pd.Timestamp:
    return pd.Timestamp(f'2026-05-{day:02}T01:00:00Z')


class VendorFinancialStorageTest(unittest.TestCase):
    def test_first_observation_later_revision_and_reappearance(self):
        first = _period()
        initial = record_snapshot('indicator', first.iloc[:0], first, _when(15))
        assert initial is not None
        self.assertTrue(initial.rows[AVAILABLE_FROM].isna().all())
        self.assertTrue(initial.rows[DOWNLOADED_AT].eq(_when(15)).all())

        amended = first.assign(eps=[1.5, 2.])
        with daily_financial_download(20260516):
            update = record_snapshot('indicator', initial.rows, amended, _when(16))
        assert update is not None
        self.assertEqual(update.rows[AVAILABLE_FROM].dropna().tolist(), [20260516])
        self.assertEqual(update.rows[REPLACED_FROM].dropna().tolist(), [20260516])
        self.assertEqual(observed_rows(update.rows).eps.tolist(), [2., 1.5])
        self.assertIsNone(record_snapshot('indicator', update.rows, amended.iloc[::-1], _when(17)))

        restore = record_snapshot('indicator', update.rows, first, _when(17))
        assert restore is not None
        self.assertEqual(restore.rows.eps.tolist(), [1., 2., 1.5, 1.])
        self.assertEqual(restore.rows[AVAILABLE_FROM].dropna().tolist(), [20260516, 20260518])
        self.assertEqual(legacy_rows(restore.rows).eps.tolist(), [2., 1.])
        self.assertEqual(legacy_rows_pl(pl.from_pandas(restore.rows)).get_column('eps').to_list(), [2., 1.])

    def test_disappearance_and_new_issuer_preserve_the_previous_row(self):
        first = _period()
        changed = first.iloc[[0]].assign(ts_code='000003.SZ', secid=3, eps=0.)
        update = record_snapshot('indicator', first, changed, _when(15))
        assert update is not None
        self.assertEqual(update.held, 2)
        self.assertEqual(update.rows[OBSERVED_UNTIL].notna().tolist(), [True, True, False])
        self.assertEqual(observed_rows(update.rows).secid.tolist(), [3])
        self.assertEqual(legacy_rows(update.rows).secid.tolist(), [1, 2, 3])
        self.assertEqual(update.rows[AVAILABLE_FROM].dropna().tolist(), [20260516])
        with self.assertRaisesRegex(ValueError, 'omitted columns'):
            record_snapshot('indicator', update.rows, changed.drop(columns='eps'), _when(16))

    def test_later_daily_download_can_replace_an_earlier_deferred_version(self):
        first = _period()
        pending = record_snapshot('indicator', first, first.assign(eps=3.), _when(15))
        assert pending is not None
        with daily_financial_download(20260515):
            result = record_snapshot('indicator', pending.rows, first.assign(eps=4.),
                                     _when(15) + pd.Timedelta(hours=2))
        assert result is not None
        self.assertEqual(result.rows.iloc[:4][REPLACED_FROM].tolist(), [20260515, 20260515, 20260516, 20260516])
        self.assertTrue(result.rows.iloc[4:][AVAILABLE_FROM].eq(20260515).all())

    def test_main_business_text_duplicates_and_missing_values(self):
        frame = _period().iloc[[0, 0]].drop(columns=['ann_date', 'eps']).assign(
            bz_item='国内销售', bz_code='D', curr_type='CNY', bz_sales=0, bz_cost=None)
        first = record_snapshot('mainbz', frame.iloc[:0], frame, _when(15))
        assert first is not None
        self.assertIsNone(record_snapshot('mainbz', first.rows, frame.assign(bz_sales=0.), _when(16)))
        changed = frame.assign(bz_cost=0.)
        update = record_snapshot('mainbz', first.rows, changed, _when(16))
        assert update is not None
        self.assertEqual(update.added, 2)
        self.assertEqual(len(observed_rows(update.rows)), 2)
        self.assertEqual(len(legacy_rows(update.rows)), 2)

    def test_patch_can_resume_without_changing_original_data_or_progress(self):
        patch_path = (Path(__file__).resolve().parents[2] / 'scripts' / '.version_patch' / '0.8.11' /
                      '001_financial_vendor_versions.py')
        namespace = runpy.run_path(str(patch_path))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / 'indicator' / year / f'indicator.{year}1231.feather' for year in ('2024', '2025')]
            for path in paths:
                path.parent.mkdir(parents=True)
                _period().to_feather(path)
            ledger = root / 'progress.sqlite'
            ledger.write_bytes(b'existing replay progress')
            source = [p.read_bytes() for p in paths]

            def save_first(frame, path, **kwargs):
                if path.name == paths[1].name:
                    raise OSError('interrupted')
                frame.to_feather(path)
                return True

            first = Context(root, '0.8.10', '0.8.11', root / 'first.log', root / 'first-backup')
            retry = Context(root, '0.8.10', '0.8.11', root / 'retry.log', root / 'retry-backup')
            with patch('src.proj.DB.DBPath.Parent', return_value=root / 'indicator'):
                with patch.dict(namespace['apply'].__globals__, {'save_df': save_first}):
                    with self.assertRaisesRegex(OSError, 'interrupted'):
                        namespace['apply'](first)
                self.assertEqual(paths[1].read_bytes(), source[1])
                namespace['apply'](retry)
                self.assertTrue(namespace['verify'](retry))
            for path, original, context in zip(paths, source, (first, retry)):
                saved = context.backup_dir / 'indicator' / path.parent.name / path.name
                self.assertEqual(saved.read_bytes(), original)
                pd.testing.assert_frame_equal(legacy_rows(pd.read_feather(path)), _period())
                self.assertTrue(pd.read_feather(path)[DOWNLOADED_AT].isna().all())
            self.assertEqual(ledger.read_bytes(), b'existing replay progress')

    def test_confirmed_scope_retires_only_held_rows_in_that_scope(self):
        baseline = _period().assign(ann_date=['20260410', '20260420'])
        fresh = baseline.iloc[[1]].assign(ts_code='000003.SZ', secid=3)
        missing = record_snapshot('indicator', baseline, fresh, _when(15))
        assert missing is not None
        result = record_snapshot('indicator', missing.rows, fresh, _when(16),
                                 confirmed_scope=('ann_date', 20260401, 20260410))
        assert result is not None
        self.assertEqual(legacy_rows(result.rows).secid.tolist(), [2, 3])
        self.assertEqual(observed_rows(result.rows).secid.tolist(), [3])

    def test_bounded_correction_preserves_archive_and_dates_an_issuer_rename(self):
        baseline = _period().assign(ann_date=['20260410', '20260420'], _retained_disclosure=[True, True])
        fresh = observed_rows(baseline).assign(secid=[1, 3], ts_code=['000001.SZ', '000003.SZ'], eps=[1., 4.])
        result = record_snapshot('indicator', baseline, fresh, _when(16), {2: 3},
                                 confirmed_scope=('ann_date', 20260420, 20260420))
        assert result is not None
        rows = result.rows.set_index('secid')
        self.assertTrue(rows.at[1, '_retained_disclosure'])
        self.assertTrue(pd.isna(rows.at[1, REPLACED_FROM]))
        self.assertEqual(rows.at[2, REPLACED_FROM], 20260517)
        self.assertEqual(rows.at[3, AVAILABLE_FROM], 20260517)

    def test_legacy_ticker_and_unchanged_original_are_compatible_after_append(self):
        current = _period().iloc[[0]].assign(f_ann_date='20260420', report_type='1', ts_code=1)
        original = _period().iloc[[0]].assign(f_ann_date='20260415', report_type='5', ts_code=1)
        baseline = pd.concat([current, original], ignore_index=True)
        fetched = pd.concat([current.assign(f_ann_date='20260414', ts_code='000001.SZ'),
                             original.assign(ts_code='000001.SZ')], ignore_index=True)
        observed = record_snapshot('income', baseline, fetched, _when(15))
        assert observed is not None
        with TemporaryDirectory() as folder:
            observed.rows.to_feather(Path(folder) / 'roundtrip.feather')
        self.assertEqual(observed_rows(observed.rows).report_type.tolist(), ['1', '5'])
        next_download = fetched.assign(f_ann_date=['20260418', '20260415'])
        next_version = record_snapshot('income', observed.rows, next_download, _when(16))
        assert next_version is not None
        raw_current = next_version.rows.loc[next_version.rows[OBSERVED_UNTIL].isna()]
        original_time = raw_current.loc[raw_current.report_type.eq('5'), DOWNLOADED_AT].tolist()
        self.assertEqual(original_time, [_when(15)])
        self.assertIn('5', legacy_rows(next_version.rows).report_type.tolist())

    def test_invalid_date_is_archived_and_does_not_hide_a_valid_original(self):
        valid = _period().iloc[[0]].assign(f_ann_date='20260420', report_type='1')
        original = valid.assign(f_ann_date='20260415', report_type='5')
        bad = valid.assign(f_ann_date='20251220')
        rows = pd.concat([valid, original, bad], ignore_index=True)
        result = record_snapshot('income', rows.iloc[:0], rows, _when(15),
                                 confirmed_scope=('f_ann_date', 20251201, 20260515))
        assert result is not None
        self.assertEqual(legacy_rows(result.rows).f_ann_date.tolist(), ['20260420', '20260415'])
        self.assertEqual(len(observed_rows(result.rows)), 3)

    def test_confirmed_vendor_snapshot_clears_imported_archive_marker(self):
        raw = _period().assign(_retained_disclosure=True)
        result = record_snapshot('indicator', raw, _period(), _when(15))
        assert result is not None
        self.assertEqual(result.added, 0)
        self.assertFalse(result.rows['_retained_disclosure'].any())
