"""Price repair fills missing predecessors; publication propagates revisions."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import pandas as pd
from src.data.util.prices import adjusted as prices
from src.proj import Dates
from tests.calendar_fixture import historical_calendar

__all__ = []


class PriceChainTest(unittest.TestCase):
    def test_force_replaces_corrupted_output_from_valid_inputs(self):
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        path = self.path('trade', 'adjprice', 20041230)
        path.write_bytes(b'truncated')
        self.assertTrue(prices.ensure_adjprice(20041230, force=True))
        self.assertEqual(pd.read_feather(path).close.item(), 10.)

    def test_equal_recalculation_preserves_price_stamp_and_summarizes(self):
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        path = self.path('trade', 'adjprice', 20041230)
        original = prices.stamp(path)
        with patch.object(prices.Logger, 'stdout') as output:
            self.assertFalse(prices.ensure_adjprices([20041230], force=True))
            output.assert_called_once()
            self.assertIn("'unchanged': 1", output.call_args.args[0])
        self.assertEqual(prices.stamp(path), original)

    def test_daily_update_ignores_stale_existing_prices_and_fills_missing(self):
        from src.data.update.custom.adjprice import AdjPriceUpdater
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        path = self.path('trade', 'adjprice', 20041230)
        original = path.read_bytes(), prices.stamp(path)
        path.with_suffix('.source.json').unlink()
        self.raw(20041231)
        AdjPriceUpdater.proceed_update(20041230, 20041231)
        self.assertEqual((path.read_bytes(), prices.stamp(path)), original)
        self.assertTrue(self.path('trade', 'adjprice', 20041231).exists())
        prices.publish_day(self.raw(20041230, values=(30.,)), 20041230)
        self.assertEqual((path.read_bytes(), prices.stamp(path)), original)
        AdjPriceUpdater.proceed_update(20041230, 20041231, overwrite=True)
        self.assertEqual(pd.read_feather(path).close.item(), 30.)

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        def path(source, key, date=None):
            return self.root / source / key / (str(date) + '.feather')
        self.path = path
        def load(source, key, date=None, **kwargs):
            p = path(source, key, date)
            return pd.read_feather(p) if p.exists() else pd.DataFrame()
        self.stack.enter_context(patch.object(prices.DB, 'path', side_effect=path))
        self.stack.enter_context(patch.object(prices.DB, 'load', side_effect=load))
        self.stack.enter_context(patch.object(prices.DB, 'dates', side_effect=lambda source,key: Dates([int(p.stem) for p in (self.root/source/key).glob('*.feather')])))
        self.stack.enter_context(patch.object(prices, 'first_date', return_value=20041230))
        self.stack.enter_context(patch.object(prices, 'listing_description', return_value=pd.DataFrame(columns=['secid','list_dt','delist_dt'])))
        self.stack.enter_context(patch.object(prices.Logger, 'stdout'))

    def raw(self, date, ids=(1,), values=(10.,)):
        frame = pd.DataFrame({'secid': ids, 'adjfactor': 1., **{c: values for c in prices.PRICE_COLS}})
        prices.atomic_frame(frame, self.path('trade', 'day', date))
        return frame

    def test_first_update_backtracks_and_carries_halted_security(self):
        self.raw(20041230, (1,2), (10.,20.))
        self.raw(20041231)
        self.assertTrue(prices.ensure_adjprice(20041231))
        result = pd.read_feather(self.path('trade','adjprice',20041231)).set_index('secid')
        self.assertEqual(result.loc[2,'close'],20.)
        self.assertFalse(prices.ensure_adjprice(20041231, reason='custom'))

    def test_missing_predecessor_never_becomes_a_new_boundary(self):
        self.raw(20041231)
        with self.assertRaisesRegex(ValueError, '20041230'):
            prices.ensure_adjprice(20041231)
        self.assertFalse(self.path('trade','adjprice',20041231).exists())

    def test_calculation_rejects_empty_previous_outside_boundary(self):
        self.raw(20041231)
        with self.assertRaisesRegex(ValueError, 'previous trading day'):
            prices.calc_adjprice(20041231, previous=pd.DataFrame())

    def test_explicit_predecessor_maps_old_ticker_before_halt_carry(self):
        previous = self.raw(20250930, (837821, 600000), (10., 20.)).drop(columns='adjfactor')
        self.raw(20251009, (920821,), (11.,))
        adjusted = prices.calc_adjprice(20251009, previous=previous)
        self.assertEqual(adjusted.set_index('secid').close.to_dict(), {920821: 11., 600000: 20.})
        self.assertEqual(previous.secid.tolist(), [837821, 600000])

    def test_explicit_predecessor_rejects_conflicting_mapped_prices(self):
        previous = self.raw(20251009, (837821, 920821), (10., 11.)).drop(columns='adjfactor')
        self.raw(20251010, (600000,), (20.,))
        with self.assertRaisesRegex(ValueError, 'duplicate previous securities'):
            prices.calc_adjprice(20251010, previous=previous)

    def test_revision_propagates_forward_and_concurrent_requests_skip(self):
        self.raw(20041230, (1,2), (10.,20.))
        self.raw(20041231)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(prices.ensure_adjprice, [20041231,20041231]))
        self.assertEqual(sorted(results),[False,True])
        revised = self.raw(20041230, (1,2), (10.,30.))
        prices.publish_day(revised,20041230, repair_history=True)
        result = pd.read_feather(self.path('trade','adjprice',20041231)).set_index('secid')
        self.assertEqual(result.loc[2,'close'],30.)

    def test_invalid_source_and_failed_publish_preserve_output(self):
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        path = self.path('trade','adjprice',20041230)
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            prices.publish_day(pd.DataFrame(),20041230)
        with patch.object(prices.os,'replace', side_effect=OSError('failed')):
            with self.assertRaises(OSError):
                prices.ensure_adjprice(20041230,force=True)
        self.assertEqual(path.read_bytes(),original)

    def test_gap_is_not_treated_as_a_holiday_or_new_seed(self):
        self.enterContext(historical_calendar())
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        self.raw(20050104)
        with self.assertRaisesRegex(ValueError, '20041231'):
            prices.ensure_adjprice(20050104)
        self.assertFalse(self.path('trade','adjprice',20050104).exists())

    def test_custom_check_skips_verified_output(self):
        from src.data.update.custom.adjprice import AdjPriceUpdater
        from src.proj import Base
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        self.assertEqual(AdjPriceUpdater.proceed_update(20041230,20041230),Base.UpdateFlag.SKIPPED)

    def test_publication_validates_before_any_write(self):
        with patch.object(prices,'atomic_frame') as write:
            with self.assertRaises(ValueError):
                prices.publish_day(pd.DataFrame({'secid':[1]}),20041230)
            write.assert_not_called()

    def test_publication_rejects_ticker_alias_collision_before_any_write(self):
        frame = self.raw(20041230, (837821, 920821), (10., 11.))
        with patch.object(prices, 'atomic_frame') as write:
            with self.assertRaisesRegex(ValueError, 'duplicate daily securities.*920821'):
                prices.publish_day(frame, 20041230)
            write.assert_not_called()

    def test_raw_publish_failure_cannot_trigger_derived_writes(self):
        frame = self.raw(20041230)
        path = self.path('trade', 'day', 20041230)
        original = path.read_bytes()
        with patch.object(prices, 'atomic_frame', side_effect=OSError('raw save failed')), \
                patch.object(prices, '_ensure_adjprice') as derived:
            with self.assertRaisesRegex(OSError, 'raw save failed'):
                prices.publish_day(frame.assign(close=11.), 20041230)
            derived.assert_not_called()
        self.assertEqual(path.read_bytes(), original)

    def test_raw_is_persistent_before_derived_builder_runs(self):
        frame = pd.DataFrame({'secid': [1], 'adjfactor': [1.], **{c: [10.] for c in prices.PRICE_COLS}})
        def check_raw(date, **kwargs):
            pd.testing.assert_frame_equal(pd.read_feather(self.path('trade', 'day', date)), frame)
            return True
        with patch.object(prices, '_ensure_adjprice', side_effect=check_raw) as derived:
            prices.publish_day(frame, 20041230)
        derived.assert_called_once()

    def test_unchanged_raw_publication_reports_skip_but_repairs_missing_prices(self):
        frame = self.raw(20041230)
        self.assertFalse(prices.publish_day(frame, 20041230))
        self.assertTrue(self.path('trade', 'adjprice', 20041230).exists())
        self.assertTrue(prices.publish_day(frame.assign(close=11.), 20041230))

    def test_bad_dates_and_empty_prices_never_publish_raw_data(self):
        valid = pd.DataFrame({'secid': [1], 'adjfactor': [1.], **{c: [10.] for c in prices.PRICE_COLS}})
        for date, frame in ((20050101, valid), (20041230, valid.assign(trade_date=20041231)),
                            (20041230, valid.assign(**{c: float('nan') for c in prices.PRICE_COLS}))):
            with self.subTest(date=date), patch.object(prices, 'atomic_frame') as write:
                with self.assertRaises(ValueError):
                    prices.publish_day(frame, date)
                write.assert_not_called()

    def test_listing_rejects_bad_revisions_without_losing_valid_reference(self):
        from src.data.util.prices.listing import update_listing_prices
        prices.atomic_frame(pd.DataFrame({'secid': [1], 'list_dt': [20041230]}),
                            self.path('information', 'description'))
        frame = self.raw(20041230).assign(preclose=8.)
        prices.atomic_frame(frame, self.path('trade', 'day', 20041230))
        self.assertTrue(update_listing_prices())
        output = self.path('information', 'list_day_price')
        original = output.read_bytes()
        for invalid in (frame.drop(columns='preclose'), frame.assign(preclose=-1.), pd.concat([frame, frame], ignore_index=True)):
            prices.atomic_frame(invalid, self.path('trade', 'day', 20041230))
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                update_listing_prices()
            self.assertEqual(output.read_bytes(), original)
        self.path('trade', 'day', 20041230).unlink()
        with self.assertRaisesRegex(ValueError, 'source missing'):
            update_listing_prices()
        self.assertEqual(output.read_bytes(), original)

    def test_query_does_not_scan_behind_existing_predecessor(self):
        self.enterContext(historical_calendar())
        self.raw(20041230, (1, 2), (10., 20.))
        self.raw(20041231)
        self.raw(20050104)
        prices.ensure_adjprice(20050104)
        self.raw(20041230, (1, 2), (10., 35.))
        with (patch.object(prices, 'fresh', wraps=prices.fresh) as fresh,
              patch.object(prices.Logger, 'stdout') as output):
            prices.ensure_adjprice(20050104)
            fresh.assert_called_once_with(20050104)
            output.assert_not_called()
        result = pd.read_feather(self.path('trade', 'adjprice', 20050104)).set_index('secid')
        self.assertEqual(result.loc[2, 'close'], 20.)

    def test_missing_ancestor_behind_existing_predecessor_is_not_scanned(self):
        self.enterContext(historical_calendar())
        self.raw(20041230, (1, 2), (10., 20.))
        self.raw(20041231)
        self.raw(20050104)
        prices.ensure_adjprice(20050104)
        self.path('trade', 'adjprice', 20041230).unlink()
        self.assertFalse(prices.ensure_adjprice(20050104))
        self.assertFalse(self.path('trade', 'adjprice', 20041230).exists())

    def test_frozen_reads_never_publish_snapshot_inputs_to_live_files(self):
        self.raw(20041230)
        prices.ensure_adjprice(20041230)
        output = self.path('trade', 'adjprice', 20041230)
        original = output.read_bytes()
        with patch.object(prices, 'snapshot_active', return_value=True), patch.object(prices, 'atomic_frame') as write:
            self.assertFalse(prices.ensure_adjprice(20041230))
            with self.assertRaisesRegex(RuntimeError, 'read snapshot'):
                prices.ensure_adjprice(20041230, force=True)
            write.assert_not_called()
        self.assertEqual(output.read_bytes(), original)
        output.unlink()
        with patch.object(prices, 'snapshot_active', return_value=True):
            with self.assertRaisesRegex(ValueError, 'frozen adjprice'):
                prices.ensure_adjprice(20041230)
        self.assertFalse(output.exists())
