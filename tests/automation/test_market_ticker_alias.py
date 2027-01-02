"""Verify the maintenance repair removes only the documented stale carry."""

from __future__ import annotations

from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.loader import TRADE
from src.data.util.prices import adjusted
from src.ops.maintenance_jobs import market_ticker_alias as repair
from src.ops.maintenance_work import _continuous, _remaining
from src.proj import DB, Dates
from tests.calendar_fixture import historical_calendar

__all__ = []


class MarketTickerAliasTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(historical_calendar())
        self.enterContext(patch.object(repair.DB, 'dates', return_value=Dates()))
        self.frame = pd.DataFrame(
            {'secid': [837821, 920821, 600000], 'close': [121.38378, 33.9612, 10.0]},
        ).set_index('secid')
        self.current = pd.Series({'close': 33.9612})
        self.stale = pd.Series({'close': 121.38378})

    def test_minute_array_mapping_preserves_values_and_shape(self):
        ids = np.array([837821, 920821, 430198, 832317], dtype=np.int32)
        np.testing.assert_array_equal(DB.secid2secid(ids), [920821, 920821, 920198, 832317])
        self.assertEqual(DB.secid2secid(ids[:0]).shape, (0,))
        self.assertEqual(ids.tolist(), [837821, 920821, 430198, 832317])

    def test_price_repair_precedes_financial_jobs_without_changing_their_dependencies(self):
        jobs = _continuous()
        ready = _remaining(jobs, {})
        first = next(job for job in jobs if ready.get(job.key) == 0)
        self.assertEqual(first.identity, 'market_ticker_alias')
        self.assertEqual(first.handler, f'{repair.__name__}:run')
        self.assertEqual(first.revision, repair._REVISION)
        assert first.stages is not None
        self.assertEqual(first.stages['labels']['after'], ['prices'])
        self.assertEqual(first.stages['prices']['after'], [])
        self.assertFalse(any(first.identity in job.after for job in jobs if job.identity.startswith('financial_')))

    def test_removes_only_the_verified_old_row_and_can_be_retried(self):
        result = repair._remove_carry(self.frame, self.current, self.stale, 'adjprice')
        assert result is not None
        expected = self.frame.drop(index=837821)
        pd.testing.assert_frame_equal(result.set_index('secid'), expected)
        self.assertIsNone(repair._remove_carry(expected, self.current, self.stale, 'adjprice'))

    def test_a_different_old_or_current_value_blocks_publication(self):
        for secid in (837821, 920821):
            frame = self.frame.copy()
            frame.loc[secid, 'close'] = 100.
            with self.subTest(secid=secid), self.assertRaisesRegex(ValueError, 'verified source'):
                repair._remove_carry(frame, self.current, self.stale, 'adjprice')

    def test_frozen_scope_resolves_past_the_local_updater_cutoff(self):
        self.assertEqual(len(repair._sessions(20251009, 20261218, 293)), 293)
        self.assertEqual(len(repair._sessions(20261113, 20261214, 22)), 22)
        with self.assertRaisesRegex(ValueError, 'Unexpected trading calendar'):
            repair._sessions(20261113, 20261214, 21)

    def test_older_calendar_cannot_add_holidays_to_the_verified_scope(self):
        dates = repair._sessions(20251009, 20261218, 293)
        with patch.object(repair.CALENDAR, 'range', return_value=sorted([*dates, *repair._EXTRA_CLOSURES])):
            self.assertEqual(repair._sessions(20251009, 20261218, 293), dates)

    def test_indexed_legacy_partition_preserves_unmapped_codes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'panel.feather'
            self.frame.to_feather(path)
            with patch.object(repair.DB, 'path', return_value=path):
                self.assertTrue(repair._has_carry('trade', 'adjprice', 20261218))
                pd.testing.assert_frame_equal(repair._read('trade', 'adjprice', 20261218), self.frame)

    def test_raw_partition_load_preserves_both_tickers_for_evidence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'panel.feather'
            self.frame.reset_index().to_feather(path)
            with patch.object(repair.DB, 'path', return_value=path):
                result = repair._read('trade', 'adjprice', 20261218)
        pd.testing.assert_frame_equal(result, self.frame)

    def test_price_stage_publishes_with_a_canonical_anchor_and_missing_factor(self):
        with TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            root = Path(directory)

            def path(source, key, day=None):
                return root / f'{source}-{key}-{day}.feather'

            def load(source, key, day=None, **kwargs):
                frame = pd.read_feather(path(source, key, day))
                return frame.assign(secid=repair.DB.secid2secid(frame.secid))

            def prices(ids, values):
                return pd.DataFrame({'secid': ids, **{col: values for col in repair.PRICE_COLS}})

            day = 20251009
            old = prices([837821, 920821], [10., 11.])
            old.to_feather(path('trade', 'adjprice', day))
            prices([920821], [10.]).to_feather(path('trade', 'adjprice', 20250930))
            pd.DataFrame({'secid': [920821], 'list_dt': [20250930], 'delist_dt': [99991231]}).to_feather(
                path('information', 'description'))
            prices([837821], [5.]).assign(adjfactor=2.).to_feather(path('trade', 'day', 20250930))
            prices([920821], [5.5]).assign(adjfactor=float('nan')).to_feather(path('trade', 'day', day))
            ledger = repair.Repair(db, lambda **_: None, 0, revision='test_alias')
            with (
                patch.object(repair.DB, 'path', side_effect=path),
                patch.object(repair.DB, 'load', side_effect=load),
                patch.object(repair.DB, 'dates', return_value=Dates([20250930, day])),
                patch.object(repair.DB.DBPath, 'PathExact', side_effect=path),
                patch.object(repair, '_sessions', return_value=[day]),
                patch.object(repair, 'price_lock', return_value=nullcontext()),
            ):
                repair._prices(ledger)
            output = path('trade', 'adjprice', day)
            pd.testing.assert_frame_equal(pd.read_feather(output), prices([920821], [11.]))
            pd.testing.assert_frame_equal(pd.read_feather(root / '.test_alias_backup' / output.name), old)
            self.assertEqual(ledger.read('prices', 'complete'), {'partitions': 1})

    def test_daily_detects_original_collision_and_resumes_after_price_publish(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            panel = root / 'panel.feather'
            checkpoints = root / 'progress.sqlite'
            with (
                patch.object(repair, '_ledger_path', return_value=checkpoints),
                patch.object(repair.DB, 'path', return_value=panel),
                patch.object(repair, 'run', return_value=('complete', 'verified')) as run,
            ):
                repair.prepare_daily(20261221)
                run.assert_not_called()

                self.frame.reset_index().to_feather(panel)
                repair.prepare_daily(20261217)
                run.assert_not_called()
                repair.prepare_daily(20261221)
                self.assertEqual(run.call_count, 1)

                self.frame.drop(index=837821).reset_index().to_feather(panel)
                checkpoints.touch()
                repair.prepare_daily(20261221)
                self.assertEqual(run.call_count, 2)

    def test_daily_resumes_interrupted_repair_and_builds_the_next_session(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        db = repair.DB
        self.enterContext(patch.object(db.DBPath, 'Parent', side_effect=lambda src, key: root / src / key))
        self.enterContext(patch.object(repair, '_ledger_path', return_value=root / 'progress.sqlite'))
        self.enterContext(patch.object(repair, 'disk_reserve_gib', return_value=0))
        self.enterContext(patch.object(db, 'dates', return_value=Dates([20261215, 20261218])))

        def save(frame, src, key, day):
            path = db.path(src, key, day)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_feather(path)
            return path

        def prices(ids, values):
            return pd.DataFrame({'secid': ids, **{col: values for col in repair.PRICE_COLS}})

        save(prices([837821], [9.]), 'trade', 'adjprice', 20250926)
        save(prices([837821], [9.]).assign(adjfactor=1.), 'trade', 'day', 20250929)
        save(prices([837821], [5.]).assign(adjfactor=2.), 'trade', 'day', 20250930)
        save(prices([920821], [16.]), 'trade', 'adjprice', 20261215)
        prev = save(prices([837821, 920821], [10., 16.8]), 'trade', 'adjprice', 20261218)
        for day, value in [(20261218, 16.8), (20261221, 17.1)]:
            save(prices([920821], [value]).assign(adjfactor=1.), 'trade', 'day', day)
        columns = ['rtn_lag1_3', 'rtn_lag1_3_open', 'rtn_lag1_3_vwap']
        labels = pd.DataFrame({'secid': [837821, 920821], **{col: [0., .05] for col in columns}})
        label = save(labels, 'labels', 'ret3_lag', 20261214)
        with self.assertRaisesRegex(ValueError, 'duplicate previous securities'):
            adjusted.ensure_adjprice(20261221)

        def interrupt(*, stage, item):
            if stage == 'labels':
                raise InterruptedError(item)

        with self.assertRaises(InterruptedError):
            repair.run(interrupt, 0.)
        for day in (20250929, 20250930):
            self.assertFalse(db.path('trade', 'adjprice', day).exists())
        stamp = repair._version(prev)
        self.assertEqual(pd.read_feather(prev).secid.tolist(), [920821])
        pd.testing.assert_frame_equal(pd.read_feather(label), labels)
        self.assertTrue(repair.prepare_daily(20261221))
        self.assertEqual(repair._version(prev), stamp)
        pd.testing.assert_frame_equal(pd.read_feather(label), labels.iloc[[1]].reset_index(drop=True))
        self.assertTrue(adjusted.ensure_adjprice(20261221))
        current = db.load('trade', 'adjprice', 20261221, vb_level='never')
        self.assertEqual(current.secid.tolist(), [920821])
        self.assertAlmostEqual(current.close.item(), 17.1)
        with patch.object(repair.Repair, 'publish') as publish:
            self.assertTrue(repair.prepare_daily(20261221))
            publish.assert_not_called()

    def test_daily_waits_for_verification_before_continuing(self):
        with (
            patch.object(repair, '_has_carry', return_value=True),
            patch.object(repair, 'run', return_value=('waiting on data', 'source mismatch')),
            self.assertRaisesRegex(RuntimeError, 'source mismatch'),
        ):
            repair.prepare_daily(20261221)

    def test_daily_detects_an_interior_partition_without_a_ledger(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def path(source, key, day):
                return root / f'{source}-{key}-{day}.feather'

            self.frame.reset_index().to_feather(path('trade', 'adjprice', 20261217))
            with (
                patch.object(repair, '_ledger_path', return_value=root / 'progress.sqlite'),
                patch.object(repair.DB, 'path', side_effect=path),
                patch.object(repair, 'run', return_value=('complete', 'verified')) as run,
            ):
                self.assertTrue(repair.prepare_daily(20261221))
                run.assert_called_once()

    def test_daily_can_retry_after_a_producer_supplies_a_missing_source(self):
        with (
            patch.object(repair, '_has_frozen_carry', return_value=True),
            patch.object(repair, '_has_carry', return_value=False),
            patch.object(repair, 'run', side_effect=repair._MissingSource('trade', 'day', 20261218)),
        ):
            self.assertFalse(repair.prepare_daily(20261221, allow_missing_sources=True))
            with self.assertRaisesRegex(FileNotFoundError, 'trade/day/20261218'):
                repair.prepare_daily(20261221)

    def test_daily_fetches_a_missing_quote_before_retrying_its_colliding_price(self):
        with (
            patch.object(repair, '_has_frozen_carry', return_value=True),
            patch.object(repair, '_has_carry', return_value=True),
            patch.object(repair, 'run', side_effect=[
                repair._MissingSource('trade', 'day', 20261218), ('complete', 'verified'),
            ]),
            patch('src.data.download.tushare.task.t01_daily.DailyQuote') as fetcher,
        ):
            self.assertTrue(repair.prepare_daily(20261221, allow_missing_sources=True))
            fetcher.return_value.update_dates.assert_called_once_with([20261218])

    def test_absent_label_is_left_for_the_daily_label_updater(self):
        with TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            path = Path(directory) / 'ret3_lag.feather'
            ledger = repair.Repair(db, lambda **_: None, 0, revision=repair._REVISION)
            with (
                patch.object(repair.DB, 'path', return_value=path),
                patch.object(repair, 'price_lock', return_value=nullcontext()),
                patch.object(repair, '_label_scope', return_value=[(3, 'ret3_lag', {'rtn_lag1_3': 'close'}, [20261214])]),
                patch.object(repair, '_read') as read,
            ):
                repair._labels(ledger)
            read.assert_not_called()
            self.assertFalse(path.is_file())
            self.assertEqual(ledger.read('labels', 'ret3_lag/20261214'), {'version': None})
            with (
                patch.object(repair.DB, 'path', return_value=path),
                patch.object(repair, '_label_scope', return_value=[(3, 'ret3_lag', {}, [20261214])]),
            ):
                self.assertFalse(repair._has_changed_target(ledger, 'labels'))
                path.touch()
                self.assertTrue(repair._has_changed_target(ledger, 'labels'))

    def test_repair_invalidates_the_adjusted_price_cache_before_labels(self):
        collection = TRADE.collections['adj']
        with (
            TemporaryDirectory() as directory,
            patch.object(repair, '_ledger_path', return_value=Path(directory) / 'progress.sqlite'),
            patch.object(repair, 'disk_reserve_gib', return_value=0),
            patch.object(repair, '_prices'),
            patch.object(repair, '_labels') as labels,
            patch.object(repair, '_check_price_suffix'),
            patch.object(collection, 'clear') as clear,
        ):
            labels.side_effect = lambda ledger: clear.assert_called_once_with()
            self.assertEqual(repair.run(lambda **_: None, 0.)[0], 'complete')
            labels.assert_called_once()

    def test_daily_reports_a_collision_published_after_the_frozen_cutoff(self):
        with (
            closing(sqlite3.connect(':memory:')) as db,
            patch.object(repair.DB, 'dates', return_value=Dates([20261218, 20261221])),
            patch.object(repair, 'price_lock', return_value=nullcontext()),
            patch.object(repair, '_has_carry', return_value=True) as check,
            self.assertRaisesRegex(ValueError, '20261221.*outside the frozen'),
        ):
            repair._check_price_suffix(repair.Repair(db, lambda **_: None, 0))
        check.assert_called_once_with('trade', 'adjprice', 20261221)

    def test_suffix_receipt_skips_unchanged_and_rechecks_replaced_files(self):
        with TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            path = Path(directory) / 'adjprice.feather'
            path.write_text('original')
            with (
                patch.object(repair.DB, 'path', return_value=path),
                patch.object(repair.DB, 'dates', return_value=Dates([20261221])),
                patch.object(repair, 'price_lock', return_value=nullcontext()),
                patch.object(repair, '_has_carry', side_effect=[False, True]) as check,
            ):
                ledger = repair.Repair(db, lambda **_: None, 0)
                repair._check_price_suffix(ledger)
                repair._check_price_suffix(ledger)
                check.assert_called_once()
                path.write_text('restored backup')
                with self.assertRaisesRegex(ValueError, '20261221.*outside the frozen'):
                    repair._check_price_suffix(ledger)
                self.assertEqual(check.call_count, 2)

    def test_continuous_reuses_the_initial_receipt_within_its_first_contract(self):
        with closing(sqlite3.connect(':memory:')) as db:
            ledger = repair.Repair(db, lambda **_: None, 0, revision=repair._REVISION)
            reports = Mock(spec=repair.StageReports)
            reports.scope = None
            reports.job = SimpleNamespace(
                revision=repair._REVISION,
                stages={'prices': {'revision': 'v1'}, 'labels': {'revision': 'v1'}},
            )
            guard = Mock(stage_reports=reports)
            with patch.object(repair, 'namespace', return_value='maint_first') as namespace:
                self.assertEqual(repair._receipt_revision(guard, ledger, 'labels'), repair._REVISION)
                namespace.return_value = 'maint_changed'
                self.assertEqual(repair._receipt_revision(guard, ledger, 'labels'), 'maint_changed')
