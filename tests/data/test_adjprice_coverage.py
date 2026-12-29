"""Coverage repairs preserve halted/unknown names and respect lifecycle bounds."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from typing import Any
import numpy as np
import pandas as pd
from src.data.util.prices import adjusted as adjprice
from src.data.update.custom import custom_index
from src.data.loader.trade_data import TradeDataAccess
from src.data.loader.data_vendor import DataVendor
from src.data.maintenance.repair_microcap import check_prices

__all__ = ['AdjpriceCoverageTest']

class AdjpriceCoverageTest(unittest.TestCase):
    def test_replaced_price_file_refreshes_missing_held_security(self):
        trade = object.__new__(TradeDataAccess)
        updated = pd.DataFrame({'secid': [1, 2], 'close': [10., 15.]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'adjprice.feather'
            updated.to_feather(path)
            with (patch.object(trade, 'get_adjprice', return_value=updated.iloc[:1]),
                  patch.object(trade, 'get', return_value=updated) as refresh,
                  patch.object(adjprice.DB, 'path', return_value=path)):
                result = trade.get_adjprice_checked(20050104, [2], ['secid', 'close'])
                self.assertEqual(result.close.tolist(), [10., 15.])
                refresh.assert_called_once_with(20050104, 'adj', overwrite=True)

    def test_rebalance_filters_on_execution_day_and_keeps_unknown(self):
        desc = pd.DataFrame({
            'secid': [1, 2, 3, 3, 4, 5],
            'list_dt': [20000101, 20000101, 20000101, 20260105, 20000101, 20260106],
            'delist_dt': [20260102, 20260106, 20250101, 99991231, 20260105, 99991231],
        })
        with (patch.object(adjprice, '_listing_intervals', return_value=desc),
              patch.object(adjprice.Logger, 'warning') as warning):
            self.assertEqual(adjprice.rebalance_candidates([1, 2, 3, 4, 5, 6], 20260102).tolist(), [2, 3, 6])
            warning.assert_called_once()

    def test_frozen_prices_bypass_live_cache_in_both_directions(self):
        trade = object.__new__(TradeDataAccess)
        live = pd.DataFrame({'secid': [1], 'close': [20.]})
        frozen = live.assign(close=10.)
        with (patch.object(trade, 'get', return_value=live) as cached,
              patch.object(trade, 'data_loader', return_value=frozen),
              patch('src.data.loader.trade_data.snapshot_active', return_value=True)):
            self.assertEqual(trade.get_adjprice(20050104, 'close').iloc[0, 0], 10.)
            self.assertEqual(trade.get_adjprice_with_ensure(20050104, [1]).close.item(), 10.)
            cached.assert_not_called()

    def test_index_projection_drops_inactive_members_before_requesting_returns(self):
        from src.proj import Dates
        from src.res.factor.core.classes.benchmark import Benchmark
        from src.res.factor.core.classes.port import Port

        base = pd.DataFrame({'secid': [600270, 2], 'weight': [.25, .75]})
        desc = pd.DataFrame({'secid': [600270, 2], 'list_dt': [20001228, 20000101],
                             'delist_dt': [20181228, 0]})
        def evolve(port, date, inplace=False):
            self.assertEqual(port.secid.tolist(), [2])
            if inplace:
                self.assertEqual(port.port.weight.tolist(), [.75])
                port.date = date
                return port
            return port.with_date(date)

        with (patch('src.res.factor.core.classes.benchmark.cached_listing_description', return_value=desc),
              patch.object(adjprice.DB, 'dates', return_value=Dates(20181227)),
              patch.object(adjprice.DB, 'load', return_value=base),
              patch.object(adjprice.DB, 'save'), patch.object(Port, 'evolve_to_date', evolve),
              patch.dict(Benchmark._instance_dict, clear=True), tempfile.TemporaryDirectory() as folder,
              patch.object(adjprice.DB, 'path', return_value=Path(folder) / 'projected')):
            bench = Benchmark('csi500')
            for date in (20190122, 20190129):
                port = bench.get(date)
                self.assertEqual(port.secid.tolist(), [2])
                self.assertEqual(port.port.weight.tolist(), [1.])
            self.assertEqual(bench.get(20181227).secid.tolist(), [600270, 2])
            (Path(folder) / 'projected').touch()
            self.assertEqual(bench.get(20190130).secid.tolist(), [2])

    def test_index_projection_persists_explicit_keys_after_weight_sorting(self):
        from src.proj import DB
        from src.proj.db.interface.db_path import DBPath
        from src.res.factor.core.classes import benchmark, port

        source_date, target_date = 20260105, 20260106
        original = pd.DataFrame({'secid': [1, 2], 'weight': [.5, .5]})
        description = pd.DataFrame({'secid': [1, 2], 'list_dt': [20000101] * 2, 'delist_dt': [0] * 2})
        returns = pd.DataFrame({'ret': [-.25, .25]}, index=pd.Index([1, 2], name='secid'))
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(DBPath, 'Parent', return_value=Path(folder)))
        self.enterContext(patch.dict(benchmark.Benchmark._instance_dict, clear=True))
        self.enterContext(patch.object(benchmark, 'cached_listing_description', return_value=description))
        self.enterContext(patch.object(port.DATAVENDOR, 'td', side_effect=lambda date: date))
        quote = self.enterContext(patch.object(port.DATAVENDOR, 'get_quote_ret', return_value=returns))
        DB.save(original, 'benchmark', 'csi500', source_date)

        bench = benchmark.Benchmark('csi500')
        result = bench.get(target_date)
        rows = DB.load('benchmark', 'csi500_projected', target_date, missing_ok=False)
        self.assertEqual(rows['secid'].tolist(), [2, 1])
        self.assertEqual(rows['date'].tolist(), [target_date, target_date])
        self.assertEqual(rows['name'].tolist(), ['csi500', 'csi500'])
        self.assertEqual(rows['weight'].tolist(), [.625, .375])
        self.assertEqual(rows['value'].tolist(), [1., 1.])
        self.assertEqual(rows['secid'].tolist(), result.secid.tolist())

        bench.clear()
        self.assertEqual(bench.get(target_date).weight.tolist(), [.625, .375])
        quote.assert_called_once()

    def test_weekly_delisting_warning_window_and_relisting(self):
        from src.data.loader.trade_data import _missing_price_warnings, _warn_missing_price, delisted_price_grace

        desc = pd.DataFrame({
            'secid': [600270, 1, 1], 'list_dt': [20001228, 20000101, 20190102],
            'delist_dt': [20181228, 20181228, None],
        })
        with (patch.object(adjprice, 'cached_listing_description', return_value=desc),
              patch.object(adjprice.Logger, 'warning') as warning,
              patch.dict(_missing_price_warnings, clear=True)):
            with delisted_price_grace(7):
                for date in (20181228, 20190104):
                    _warn_missing_price(date, 600270, 'test', None, 'close')
                warning.assert_not_called()
                for date in (20181227, 20190105, 20190122, 20190129):
                    _warn_missing_price(date, 600270, 'test', None, 'close')
                for secid in (1, 2):  # relisted and unknown
                    _warn_missing_price(20190103, secid, 'test', None, 'close')
                self.assertEqual(warning.call_count, 6)
            _warn_missing_price(20181228, 600270, 'test', None, 'close')
            self.assertEqual(warning.call_count, 7)

    def test_plain_read_and_complete_holdings_do_not_ensure(self):
        frame = pd.DataFrame({'secid': [1], 'close': [10.]})
        fake: Any = SimpleNamespace(get=Mock(return_value=frame))
        fake.get_adjprice = lambda date: TradeDataAccess.get_adjprice(fake, date)
        with patch.object(adjprice, 'ensure_adjprice') as ensure:
            TradeDataAccess.get_adjprice(fake, 20050104)
            TradeDataAccess.get_adjprice_checked(fake, 20050104, [1])
        ensure.assert_not_called()
        self.assertFalse(any(c.kwargs.get('overwrite') for c in fake.get.call_args_list))

    def test_unresolved_holdings_warn_and_portfolio_returns_zero(self):
        frame = pd.DataFrame({'secid': [1], 'close': [10.], 'open': [11.]})
        trade: Any = SimpleNamespace(get=Mock(return_value=frame))
        trade.get_adjprice = lambda date: TradeDataAccess.get_adjprice(trade, date)
        trade.get_adjprice_checked = lambda *a: TradeDataAccess.get_adjprice_checked(trade, *a)
        vendor: Any = SimpleNamespace(TRADE=trade)
        from src.data.loader.trade_data import _missing_price_warnings

        _missing_price_warnings.clear()
        with (patch.object(adjprice, 'ensure_adjprice') as ensure,
              patch.object(adjprice, 'atomic_frame') as write,
              patch('src.data.loader.trade_data.Logger.warning') as warning):
            for _ in range(2):
                result = DataVendor.get_quote_ret(vendor, 20041231, 20050104, 'close', 'open', [1, 2])
                self.assertEqual(result.index.tolist(), [1, 2])
                self.assertEqual(result.loc[2, 'ret'], 0.)
                np.testing.assert_allclose(result.loc[[1], 'ret'].to_numpy(), [.1])
            self.assertEqual(warning.call_count, 2)
            self.assertTrue(all('secid=2' in str(c) for c in warning.call_args_list))
            ensure.assert_not_called()
            write.assert_not_called()

    def test_precomputed_portfolio_quotes_use_held_prices_on_listing_day(self):
        frames = {
            20260106: pd.DataFrame({'secid': [1, 2], 'close': [12., 30.]}),
            20260107: pd.DataFrame({'secid': [1, 3], 'close': [15., 10.]}),
        }
        trade = Mock()
        trade.get_adjprice.side_effect = lambda date, fields: frames[date][fields]
        trade.get_adjprice_checked.side_effect = lambda date, ids, fields: frames[date][fields]
        vendor: Any = SimpleNamespace(TRADE=trade)
        panel = DataVendor.get_quote_ret(vendor, 20260106, 20260107, portfolio=True)
        held = DataVendor.get_quote_ret(vendor, 20260106, 20260107, secid=[1, 2, 3])
        self.assertEqual(panel.ret.to_dict(), {1: .25})
        self.assertEqual(held.ret.to_dict(), {1: .25, 2: 0., 3: 0.})
        trade.period_return.assert_not_called()

    def quotes(self, ids, prices):
        return pd.DataFrame({'secid': ids, 'adjfactor': 2., **{c: prices for c in adjprice.PRICE_COLS}})

    def test_multiple_listing_intervals_writer_coverage_and_repair_agree(self):
        desc = pd.DataFrame({'secid': [600018, 600018],
                             'list_dt': [20061026, 20000719],
                             'delist_dt': [99991231, 20061020]})
        day = self.quotes([600018, 999999], [7.62, 10.])
        previous = day.drop(columns='adjfactor')
        for date, included in ((20000718, False), (20000719, True),
                               (20041231, True), (20061019, True),
                               (20061020, False), (20061025, False),
                               (20061026, True), (20261118, True)):
            with (self.subTest(date=date),
                  patch.object(adjprice, 'listing_description', return_value=desc),
                  patch.object(adjprice.DB, 'load', return_value=day)):
                result = adjprice.calc_adjprice(date, previous)
                self.assertEqual(600018 in result.secid.values, included)
                self.assertIn(999999, result.secid.values)
                self.assertTrue(adjprice.covers_day(result, day, date))
                if included:
                    np.testing.assert_allclose(result.loc[result.secid.eq(600018), 'close'].to_numpy(dtype=float), [15.24])
                    self.assertFalse(adjprice.covers_day(result[result.secid != 600018], day, date))
                with patch.object(adjprice.DB, 'load', side_effect=[day, result]):
                    check_prices(date)

    def test_unknown_quote_and_halted_previous_survive_but_inactive_removed(self):
        day = self.quotes([1, 920306, 3, 4], [10., 9.88, 5., 6.])
        previous = self.quotes([2, 5, 6], [20., 30., 40.]).drop(columns='adjfactor')
        desc = pd.DataFrame({'secid': [1, 2, 3, 4, 6], 'list_dt': [20000101, 20000101, 20261101, 20000101, 20000101],
                             'delist_dt': [99991231, 99991231, 99991231, 20261029, 20261028]})
        with (patch.object(adjprice.DB, 'load', return_value=day),
              patch.object(adjprice, 'listing_description', return_value=desc)):
            result = adjprice.calc_adjprice(20261029, previous).set_index('secid')
        self.assertEqual(set(result.index), {1, 2, 5, 920306})
        self.assertEqual(result.loc[2, 'close'], 20.)
        self.assertEqual(result.loc[920306, 'close'], 19.76)

    def test_coverage_missing_cells_and_intentional_exclusions(self):
        day = self.quotes([1, 2], [10., 20.])
        desc = pd.DataFrame({'secid': [2], 'list_dt': [20270101], 'delist_dt': [99991231]})
        good = self.quotes([1], [20.])
        with patch.object(adjprice, 'listing_description', return_value=desc):
            self.assertTrue(adjprice.covers_day(good, day, 20261029))
            self.assertFalse(adjprice.covers_day(good.assign(close=np.nan), day, 20261029))
            self.assertFalse(adjprice.covers_day(pd.DataFrame(), day, 20261029))

    def test_frozen_missing_holdings_are_read_only(self):
        trade = object.__new__(TradeDataAccess)
        frozen = pd.DataFrame({'secid': [1], 'close': [10.]})
        with (patch.object(trade, 'get') as cached,
              patch.object(trade, 'data_loader', return_value=frozen),
              patch('src.data.loader.trade_data.snapshot_active', return_value=True),
              patch.object(adjprice, 'ensure_adjprice') as ensure,
              patch.object(adjprice, 'atomic_frame') as write):
            result = trade.get_adjprice_with_ensure(20050104, [1, 2], ['secid', 'close'])
            self.assertEqual(result.secid.tolist(), [1])
            cached.assert_not_called()
            ensure.assert_not_called()
            write.assert_not_called()

    def test_writer_replaces_atomically_and_preserves_original_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'adjprice.feather'
            original = self.quotes([1], [10.])
            original.to_feather(path)
            new = self.quotes([1, 2], [20., 40.])
            with (patch.object(adjprice.DB, 'path', return_value=path),
                  patch.object(adjprice, 'calc_adjprice', return_value=new),
                  patch.object(adjprice.os, 'replace', side_effect=OSError('write failed'))):
                with self.assertRaisesRegex(OSError, 'write failed'):
                    adjprice.atomic_frame(new, path)
            pd.testing.assert_frame_equal(pd.read_feather(path), original)
            with (patch.object(adjprice.DB, 'path', return_value=path),
                  patch.object(adjprice, 'calc_adjprice', return_value=new)):
                adjprice.atomic_frame(new, path)
            pd.testing.assert_frame_equal(pd.read_feather(path), new)

    def test_microcap_uses_exchange_filtered_universe(self):
        ids = [1, 2, 3, 4, 920306, 830001, 430001]
        valuation = pd.DataFrame({'secid': ids, 'free_share': 1., 'close': [10., 20., 30., 40., 1., 2., 3.]})
        with (patch.object(custom_index.DATAVENDOR.TRADE, 'get_val', return_value=valuation),
              patch.object(custom_index.DATAVENDOR.INFO, 'get_desc', return_value=pd.DataFrame({'secid': ids[:4]})) as desc,
              patch.object(custom_index.DATAVENDOR.INFO, 'get_data_exclusions', return_value=pd.DataFrame({'secid': []}))):
            weights = custom_index.MicroCap_400().rebalance_portfolio(20261029)
        self.assertEqual(weights.secid.tolist(), [1, 2])
        self.assertEqual(desc.call_args.kwargs['exchange'], ['SZSE', 'SSE'])
