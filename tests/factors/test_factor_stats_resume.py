"""Resume must rebuild missing current-version group statistics from predictions."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch
from typing import Any

import numpy as np
import pandas as pd
from pyarrow import feather

from src.shared.numeric.return_version import RETURN_VERSION
from src.proj import CALENDAR, Const
from src.res.factor.analytic.factor_perf import FactorPerfTest
from src.res.factor.core.classes.stock_factor import CacheFactorStats, FactorStats, StockFactor
from src.res.model.callback.test.detail import DetailedAlphaAnalysis

__all__ = ['FactorStatsResumeTest']


class FactorStatsResumeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'factor_perf_test' / 'factor_stats' / RETURN_VERSION
        self.dates = np.array([20260105, 20260112, 20260119])
        self.required = FactorPerfTest.required_group_stats()
        for name in ('ic', 'ic_indus', 'style_corr'):
            self.write(name, 'bm=market', self.dates)

    def write(self, name, key, dates):
        folder = self.path / name
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'date': dates}).to_feather(folder / f'{key}.feather')

    def groups(self, dates=None, old=False, skip=None):
        for i, params in enumerate(self.required):
            if i == skip:
                continue
            params = dict(params)
            if old:
                params.pop('grouping_version')
            self.write('group_perf', FactorStats.param_to_str(params),
                       self.dates if dates is None else dates)

    def saved(self):
        return FactorPerfTest.factor_stats_saved_dates(self.root)

    def test_indexed_ic_cache_survives_flat_republication_and_append(self):
        params = {'bm': 'market'}
        first = pd.DataFrame({'score': [.4]}, index=pd.Index(self.dates[:1], name='date'))
        first = first.rename_axis(columns='factor_name')
        latest = pd.DataFrame({'score': [.3]}, index=pd.Index(self.dates[1:2], name='date'))
        latest = latest.rename_axis(columns='factor_name')
        original = self.path / 'ic' / 'bm=market.feather'
        first.to_feather(original)

        stat = FactorStats('ic')
        stat.load(original.parent)
        stat.append_stat(params, latest, keys=['date'])
        stat.save(original.parent)
        round_trip = feather.read_table(original).to_pandas()
        pd.testing.assert_frame_equal(round_trip, pd.concat([first, latest]).reset_index().rename_axis(columns=None))

        loaded = FactorStats('ic')
        loaded.load(original.parent)
        pd.testing.assert_frame_equal(loaded.get_stat(params), round_trip)

    def test_resume_prefers_current_cache_and_keeps_prior_dates_before_cutover(self):
        self.groups()
        np.testing.assert_array_equal(self.saved(), self.dates)
        for child in self.path.iterdir():
            child.rename(self.path.parent / child.name)
        self.path.rmdir()
        np.testing.assert_array_equal(self.saved(), self.dates)
        self.assertEqual(FactorPerfTest(test_path=self.root).factor_stats_resume_path, self.path.parent)
        self.write('ic', 'bm=market', self.dates)
        self.assertEqual(self.saved().size, 0)
        self.assertEqual(FactorPerfTest(test_path=self.root).factor_stats_resume_path, self.path)

    def test_unversioned_history_is_not_complete(self):
        self.groups(old=True)
        self.assertEqual(self.saved().size, 0)

    def test_wrong_version_is_not_complete(self):
        for params in self.required:
            self.write('group_perf', FactorStats.param_to_str(params | {'grouping_version': 'old'}), self.dates)
        self.assertEqual(self.saved().size, 0)

    def test_absent_group_directory_is_not_complete(self):
        self.assertEqual(self.saved().size, 0)

    def test_each_required_variant_must_exist(self):
        for i, params in enumerate(self.required):
            if params['bm'] == 'csi2000':
                continue
            with self.subTest(params=params):
                self.groups()
                (self.path / 'group_perf' / f'{FactorStats.param_to_str(params)}.feather').unlink()
                self.assertEqual(self.saved().size, 0)

    def test_partial_current_coverage_and_stale_files(self):
        self.groups(old=True)
        self.groups(self.dates[1:])
        np.testing.assert_array_equal(self.saved(), self.dates[1:])
        self.groups()
        self.groups(self.dates[:1], old=True)
        np.testing.assert_array_equal(self.saved(), self.dates)

    def test_one_current_variant_has_a_history_hole(self):
        self.groups()
        params = next(p for p in self.required if p.get('rank') and p['bm'] != 'csi2000')
        self.write('group_perf', FactorStats.param_to_str(params), self.dates[[0, 2]])
        np.testing.assert_array_equal(self.saved(), self.dates[[0, 2]])

    def test_empty_current_variant_is_not_complete(self):
        self.groups()
        self.write('group_perf', FactorStats.param_to_str(self.required[0]), [])
        self.assertEqual(self.saved().size, 0)

    def test_style_corr_resume_matches_independent_full_cross_sections(self):
        from src.res.factor.core.stats.factor import calc_style_corr
        frame = pd.DataFrame(
            [(d, i, (i + k) % 7, 6 - i) for k, d in enumerate(self.dates) for i in range(7)],
            columns=['date', 'secid', 'best', 'last'])
        style = frame.set_index(['date', 'secid'])[['best']].rename(columns={'best': 'size'})
        def exposures(secids, dates):
            frame = style[style.index.get_level_values('date').isin(dates)]
            return SimpleNamespace(to_dataframe=lambda: frame)
        def factor(dates):
            return StockFactor(frame[frame.date.isin(dates)].copy(), factor_names=['best', 'last'])
        with patch('src.res.factor.core.stats.factor.DATAVENDOR.risk_style_exp', side_effect=exposures) as load:
            full = calc_style_corr(factor(self.dates))
            first = factor(self.dates[:2])
            calc_style_corr(first)
            first.cache_factor_stats.save(self.path)
            last = factor(self.dates[2:]).set_pseudo_date(self.dates)
            last.cache_factor_stats.load(self.path)
            resumed = calc_style_corr(last)
            np.testing.assert_array_equal(load.call_args.args[1], self.dates[2:])
        pd.testing.assert_frame_equal(full, resumed)
        self.assertEqual(len(resumed), 6)

    def test_legacy_stats_without_style_request_full_sample_history(self):
        self.groups()
        (self.path / 'style_corr' / 'bm=market.feather').unlink()
        self.assertEqual(self.saved().size, 0)

    def test_first_style_backfill_rechecks_provisional_legacy_returns(self):
        (self.path / 'style_corr' / 'bm=market.feather').unlink()
        cache = CacheFactorStats()
        cache.load(self.path, refresh_legacy_returns_on=self.dates[-1:])
        np.testing.assert_array_equal(cache.ic.get_stat({'bm':'market'}).date, self.dates[:-1])

    def test_direct_cache_check_rejects_old_version(self):
        self.groups(old=True)
        self.assertEqual(CacheFactorStats.saved_dates(self.path).size, 0)

    def test_csi2000_exclusion_is_preserved(self):
        self.groups()
        self.write('group_perf', FactorStats.param_to_str(FactorStats.group_perf_params('csi2000')), [])
        np.testing.assert_array_equal(self.saved(), self.dates)

    def test_resume_loads_missing_history_and_rebuilds_without_training(self):
        self.groups(old=True)
        self.groups(self.dates[1:])
        loaded = []

        def get_factor(dates):
            loaded.extend(dates.tolist())
            frame = pd.DataFrame([(date, secid, float(secid)) for date in dates for secid in range(100)],
                                 columns=['date', 'secid', 'best'])
            return StockFactor(frame, factor_names=['best'])

        # The callback samples every fifth trading day before comparing coverage.
        callback: Any = SimpleNamespace(test_dates=np.repeat(self.dates, 5), snap_folder=self.root,
                                   get_factor=get_factor, record=SimpleNamespace(retrained_models=[]))
        with patch.object(type(Const.Model), 'resume_factor_perf', new_callable=PropertyMock, return_value=True):
            factor = DetailedAlphaAnalysis.get_factor_for_factor_test(callback)
        self.assertEqual(loaded, [int(self.dates[0])])
        np.testing.assert_array_equal(factor.date, self.dates)
        cache = CacheFactorStats()
        # Seed current cached results, then exercise the real group computation.
        for params in self.required:
            cache.group_perf.update_stat(params, pd.DataFrame({
                'date': self.dates[1:], 'factor_name': 'best', 'group': 1,
                'group_ret': .01, 'start': self.dates[1:], 'end': self.dates[1:]}))
        factor.cache_factor_stats = cache
        frame = factor.frame().assign(ret=lambda df: df['best'] / 1000)
        with patch.object(factor, 'frame_with_cols', return_value=frame) as inputs:
            for params in self.required:
                factor.benchmark = params['bm']
                result = factor.eval_group_perf(params['n'], params['lag'], params['gp'],
                                                params['exc'], params['ret'], as_rank=params.get('rank', False))
                np.testing.assert_array_equal(np.sort(result.date.unique()), self.dates)
            for call in inputs.call_args_list:
                np.testing.assert_array_equal(call.kwargs['dates'], self.dates[:1])
        with patch.object(CALENDAR, "updated", return_value=20260301):
            cache.save(self.path)
        np.testing.assert_array_equal(self.saved(), self.dates)
        callback.get_factor = Mock(side_effect=get_factor)
        with patch.object(type(Const.Model), 'resume_factor_perf', new_callable=PropertyMock, return_value=True):
            DetailedAlphaAnalysis.get_factor_for_factor_test(callback)
        np.testing.assert_array_equal(callback.get_factor.call_args.args[0], self.dates[-1:])
