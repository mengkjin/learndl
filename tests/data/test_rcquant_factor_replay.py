import sqlite3
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import polars as pl

from src.data import DATAVENDOR
from src.data.download.other_source.rcquant import sec_minute_downstream as replay
from src.data.download.other_source.rcquant.sec_none_migration import EveningEnded, Migration
from src.data.util import DFCollection, PLDFCollection
from src.res.factor.defs.stock.level0.highfreq import hf_correlation as hf
from src.res.factor.defs.stock.level1.behavior import _umr_inputs as umr


class MinuteFactorReplayTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.job = Migration(self.root, self.root, db, None)

    def test_shared_windows_match_all_factors_and_only_load_each_source_day_once(self):
        factors = [getattr(hf, name)() for name in hf.__all__]
        last = 20250422
        days = list(map(int, DATAVENDOR.CALENDAR.trailing(last, 21, 'td')))
        fallback = days[5]
        reads = Counter()
        market = DATAVENDOR.MKLINE

        def load(day, key):
            reads[day, key] += 1
            if day == fallback and key == 'min':
                return pl.DataFrame()
            rng = np.random.default_rng(day)
            return pl.DataFrame({'secid': np.repeat([1, 2, 3], 8), 'minute': list(range(8)) * 3,
                                 'volume': rng.integers(0, 20, 24), 'vwap': rng.random(24),
                                 'open': rng.random(24) + 1, 'close': rng.random(24) + 1})

        with (patch.object(market, 'pl_collections', {k: PLDFCollection(60, 'date') for k in ('min', '5min')}),
              patch.object(market, 'data_loader', side_effect=load),
              patch.object(DATAVENDOR, 'secid', return_value=np.array([1, 2, 3, 4]))):
            expected = {(f.factor_name, d): f(d) for d in days[-2:] for f in factors}
            market.clear_all()
            reads.clear()
            summaries = {}
            with patch.object(market, 'inday_corr_from_bars', wraps=market.inday_corr_from_bars) as calc:
                for d in days[-2:]:
                    with hf.shared_correlation_window(summaries, d, factors, lambda: None):
                        for f in factors:
                            pd.testing.assert_frame_equal(f(d), expected[f.factor_name, d], atol=1e-12, rtol=1e-10)
                    self.assertEqual(len(summaries), 20)
                    self.assertTrue(all(len(cache) == 0 for cache in market.pl_collections.values()))
                self.assertEqual(calc.call_count, 6 * 21)
            self.assertEqual(reads, Counter([(d, 'min') for d in days] + [(fallback, '5min')]))

    def test_partial_windows_compute_only_still_needed_signals(self):
        beta, beta_std, corr = hf.inday_mkt_beta(), hf.inday_mkt_beta_std(), hf.inday_mkt_corr()
        days = list(map(int, DATAVENDOR.CALENDAR.trailing(20250422, 21, 'td')))
        signals = Counter()
        cache = {}

        def reduce(day, *, beta, **kwargs):
            signals[day, beta] += 1
            return pl.DataFrame({'secid': [1], 'value': [1.0]})

        with (patch.object(DATAVENDOR.MKLINE, 'get_kline', side_effect=lambda day, **kwargs: day),
              patch.object(DATAVENDOR.MKLINE, 'clear_all'),
              patch.object(DATAVENDOR.MKLINE, 'inday_corr_from_bars', side_effect=reduce)):
            with hf.shared_correlation_window(cache, days[-2], [beta], lambda: None):
                self.assertEqual(hf.inday_corr_avg(days[-2], 20, 'beta').item(), 1.0)
            with hf.shared_correlation_window(cache, days[-1], [beta_std, corr], lambda: None):
                self.assertEqual(hf.inday_corr_std(days[-1], 20, 'beta').item(), 0.0)
        self.assertEqual(signals, Counter([(d, True) for d in days] + [(d, False) for d in days[1:]]))

    def test_minute_cache_rolls_after_60_and_accepts_up_to_1000_dates(self):
        market = DATAVENDOR.MKLINE
        days = list(map(int, DATAVENDOR.CALENDAR.trailing(20250422, 1001, 'td')))
        self.assertEqual(len(days), 1001)
        for key in ('min', '5min'):
            config = market.pl_collections[key]
            self.assertEqual((config.max_len, config.hard_max_len), (60, 1000))
            cache = PLDFCollection(config.max_len, 'date', hard_max_len=config.hard_max_len, name=key)
            with (self.subTest(key=key), patch.object(market, 'pl_collections', {key: cache}),
                  patch.object(market, 'data_loader', side_effect=lambda d, k: pl.DataFrame({'x': [d]})) as loader):
                for d in reversed(days[:61]):
                    market.get_pl(d, key)
                self.assertEqual(cache.dates, list(reversed(days[:60])))
                for request in (market.gets_pl, market.loads):
                    with self.assertRaisesRegex(MemoryError, f'{key} hard date limit 1000 exceeded: 1001'):
                        request(days, key)
                self.assertEqual(loader.call_count, 61)
                self.assertEqual(cache.dates, list(reversed(days[:60])))
                result = market.gets_pl(days[1:], key)
                self.assertIsInstance(result, pl.DataFrame)
                self.assertEqual(result['x'].to_list(), days[1:])
                self.assertEqual(cache.dates, days[-60:])

    def test_explicit_minute_writes_roll_and_reject_an_oversized_preload(self):
        a, b, c = 20250421, 20250422, 20250423
        cache = PLDFCollection(1, 'date', hard_max_len=2)
        source = pd.DataFrame({'date': [a, b, c], 'x': [11, 12, 13]}).set_index('date')
        with self.assertRaises(MemoryError):
            cache.add_long_frame(source)
        loader = Mock()
        with self.assertRaises(MemoryError):
            cache.ensure_dates([a, b, c], loader, overwrite=True)
        loader.assert_not_called()
        self.assertFalse(cache)
        cache.add_long_frame(source.iloc[:2])
        self.assertEqual(cache.dates, [b])
        self.assertIsInstance(cache.data_frames[b], pl.DataFrame)
        cache.add(c, pl.DataFrame({'x': [13]}))
        self.assertEqual(cache.dates, [c])
        cache.add_one_day(a, pl.DataFrame({'x': [11]}))
        self.assertEqual(cache.get(a)['x'].item(), 11)
        self.assertEqual(cache.dates, [a])

    def test_concurrent_requests_count_inflight_dates_and_release_them_after_failure(self):
        cache = PLDFCollection(1, 'date', hard_max_len=2)
        started, finish = Event(), Event()
        a, b, c = 20250421, 20250422, 20250423

        def failing_load(day):
            started.set()
            self.assertTrue(finish.wait(timeout=5))
            raise OSError('failed to load')

        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(cache.ensure_dates, [a, b], failing_load)
            try:
                self.assertTrue(started.wait(timeout=5))
                loader = Mock()
                with self.assertRaisesRegex(MemoryError, '3 distinct dates .*1 requested, 2 already reserved'):
                    cache.read_day(c, loader)
                loader.assert_not_called()
            finally:
                finish.set()
            with self.assertRaises(OSError):
                pending.result(timeout=5)
        self.assertFalse(cache)
        frame = cache.read_day(c, lambda day: pl.DataFrame({'x': [day]}))
        assert frame is not None
        self.assertEqual(frame['x'].item(), c)

    def test_trimming_preserves_a_live_batch_larger_than_retention(self):
        cache = PLDFCollection(1, 'date', hard_max_len=3)
        days = [20250421, 20250422, 20250423]
        started, finish = Event(), Event()

        def load(day):
            if day == days[-1]:
                started.set()
                self.assertTrue(finish.wait(timeout=5))
            return pl.DataFrame({'x': [day]})

        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(cache.read_many, days, load)
            try:
                self.assertTrue(started.wait(timeout=5))
                cache.truncate()
                self.assertEqual(cache.gets(days[:2])['x'].to_list(), days[:2])
                cached_only = Mock()
                self.assertEqual(cache.read_many(days[:2], cached_only)['x'].to_list(), days[:2])
                cached_only.assert_not_called()
            finally:
                finish.set()
            self.assertEqual(pending.result(timeout=5)['x'].to_list(), days)
        self.assertEqual(cache.dates, days[-1:])

    def test_truncation_releases_actual_rows_of_merged_daily_inputs(self):
        cache = DFCollection(2, 'date')
        for day in [20250421, 20250422, 20250423]:
            cache.add(day, pd.DataFrame({'value': [1, 2]}))
        cache.gets([20250422, 20250423])
        cache.truncate()
        self.assertEqual(cache.long_frame.index.tolist(), [20250422, 20250422, 20250423, 20250423])
        self.assertTrue(cache.get(20250421).empty)

    def test_interrupted_date_batch_reuses_only_published_pairs(self):
        days = [20250421, 20250422]
        first, second = 'umr_raw_1m', 'umr_new_1m'
        factors = []
        for name in (first, second):
            f = Mock(factor_name=name, db_src='stock_factor', db_key=name)
            f.target_dates.return_value = days
            factors.append(f)
        stage = 'old_revision_factors'
        self.job.mark(stage, f'{first}/{days[0]}')
        (self.root / f'{first}.{days[0]}').touch()
        self.job.mark(stage, f'{second}/{days[0]}')  # Receipt survived, file did not.
        written = []
        requested = []

        def path(src, key, day):
            return self.root / f'{key}.{day}'

        def save(job, df, src, key, day):
            inputs = umr._current_inputs.get()
            assert inputs is not None and inputs.date == day
            requested.append(inputs.requests)
            if len(written) == 2 and interrupt:
                raise EveningEnded()
            path(src, key, day).touch()
            written.append((key, day))

        def run_values():
            plan = replay._factor_value_plan(self.job, stage, 'UMR factors', factors, *days)
            replay._factor_values(self.job, stage, 'UMR factors', plan)

        interrupt = True
        with (patch.object(replay.DB, 'path', side_effect=path), patch.object(replay, '_save_daily', side_effect=save),
              patch.object(DATAVENDOR, 'data_storage_control'), patch.object(DATAVENDOR.MKLINE, 'clear_all')):
            with self.assertRaises(EveningEnded):
                run_values()
            self.assertIsNone(umr._current_inputs.get())
            self.assertIsNone(self.job.read(stage, f'{second}/{days[1]}'))
            interrupt = False
            run_values()
            run_values()
        self.assertEqual(written, [(second, days[0]), (first, days[1]), (second, days[1])])
        both = {umr.UMR_FACTORS[first], umr.UMR_FACTORS[second]}
        self.assertEqual(requested, [{umr.UMR_FACTORS[second]}, both, both, {umr.UMR_FACTORS[second]}])

    def test_umr_resumes_the_five_pending_values_on_the_first_day(self):
        day = 20250425
        stage = f'{replay.RESUME_REVISION}_factors'
        completed = {'umr_new_1m', 'umr_new_3m', 'umr_new_6m'}
        factors = [Mock(factor_name=name, db_src='stock_factor', db_key=name) for name in umr.UMR_FAMILY.members]
        for factor in factors:
            factor.target_dates.return_value = [day]
            if factor.factor_name in completed:
                self.job.mark(stage, f'{factor.factor_name}/{day}')
                (self.root / factor.factor_name).touch()

        output = StringIO()

        def save_after_plan(*args):
            log = output.getvalue()
            self.assertRegex(log, r'\d{2}:\d{2}:\d{2}\|INFO[^\n]*UMR factors plan')
            self.assertIn('starting 20250425 | 5 pending', log)

        with (redirect_stderr(output),
              patch.object(replay.DB, 'path', side_effect=lambda src, name, day: self.root / name),
              patch.object(replay, '_save_daily', side_effect=save_after_plan) as save,
              patch.object(DATAVENDOR, 'data_storage_control'),
              patch.object(DATAVENDOR.MKLINE, 'clear_all')):
            plan = replay._factor_value_plan(self.job, stage, 'UMR factors', factors, day, day)
            replay._factor_values(self.job, stage, 'UMR factors', plan)
        self.assertEqual({call.args[3] for call in save.call_args_list}, set(umr.UMR_FAMILY.members) - completed)
        self.assertEqual(save.call_count, 5)

    def test_stats_reuse_requires_dates_in_the_stored_table(self):
        dates = [20250421, 20250422]
        f = Mock(factor_name='beta')
        f.stats_target_dates.return_value = {'daily': dates}
        stage = 'old_revision_factors'
        self.job.mark(stage, 'beta/daily/20250421-20250422')
        f.stats_stored_dates.side_effect = [{'daily': dates[:1]}, {'daily': dates}]
        replay._factor_stats(self.job, stage, f, *dates)
        replay._factor_stats(self.job, stage, f, *dates)
        self.assertEqual(f.update_periodic_stats.call_count, 1)

    def test_partial_stats_do_not_publish_or_mark_until_the_recomputed_batch_is_complete(self):
        dates = [20250421, 20250422]
        factor = hf.inday_mkt_beta()
        stage = 'revision_factors'
        item = f'{factor.factor_name}/daily/20250421-20250422'
        table = self.root / 'daily.feather'
        old = pd.DataFrame({'date': dates, 'ic': [-1., -2.]})
        fresh = pd.DataFrame({'date': dates, 'ic': [1., 2.]})
        old.to_feather(table)
        with (patch.object(factor, 'stats_target_dates', return_value={'daily': dates}),
              patch.object(factor, 'stats_stored_dates', return_value={'daily': dates}),
              patch.object(factor, 'Factor') as calculate,
              patch.object(replay.DB, 'path', return_value=table),
              patch.object(replay.DB, 'load', side_effect=lambda *a, **kw: pd.read_feather(table)),
              patch.object(replay, 'DBPath') as descriptor):
            descriptor.return_value.path_exact.return_value = table
            calculate.return_value.daily_stats.side_effect = [fresh.iloc[:1].copy(), fresh]
            with self.assertRaisesRegex(ValueError, 'missing dates.*20250422'):
                replay._factor_stats(self.job, stage, factor, *dates)
            self.assertIsNone(self.job.read(stage, item))
            pd.testing.assert_frame_equal(pd.read_feather(table), old)
            replay._factor_stats(self.job, stage, factor, *dates)
            self.assertTrue(self.job.read(stage, item))
            self.assertEqual(pd.read_feather(table)['ic'].tolist(), [1., 2.])
            replay._factor_stats(self.job, stage, factor, *dates)
            self.assertEqual(calculate.call_count, 2)
