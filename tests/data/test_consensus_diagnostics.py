"""Synthetic controls for the independent consensus replay and change attribution."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader.data_vendor import DATAVENDOR
from src.res.factor.defs.stock.level0.analyst.adjustment import get_npro_adjustment
from tests.data.consensus_diagnostics import (
    _REVISIONS, _blend, _compare, _input_stats, _revisions, _sequence, _signals, _weighted,
)

__all__ = ['ConsensusDiagnosticsTest']


class ConsensusDiagnosticsTest(TestCase):
    def test_decay_and_missing_fields(self):
        # January 1 to June 29 of a leap year is exactly one half-life.
        rows = pd.DataFrame({'secid': [1, 1, 2, 3, 4, 4],
                             'report_date': [20240101, 20240629, 20240629, 20240629, 20240101, 20240629],
                             'np': [9., np.nan, np.nan, 0., 0., 9.],
                             'eps': [np.nan, -3., 2., 0., 3., 6.]}, index=[2, 3, 6, 7, 11, 15])
        rows = rows.assign(op_rt=rows.np, op_pr=rows.np, tp=rows.np, roe=rows.eps)
        old, valid = _weighted(rows, 20240629)
        for key in ['np', 'sales', 'tp', 'op']:
            np.testing.assert_allclose(old[key], [30000, 0, 0, 60000])
            np.testing.assert_allclose(valid[key], [90000, np.nan, 0, 60000])
        for key in ['eps', 'roe']:
            np.testing.assert_allclose(old[key], [-2, 2, 0, 5])
            np.testing.assert_allclose(valid[key], [-3, 2, 0, 5])
        with self.assertRaisesRegex(ValueError, 'decision window'):
            _weighted(rows, 20240628)

    def test_ftm_weights_fallback_and_all_missing(self):
        a = pd.Series([12., -4., 0., np.nan], index=[1, 2, 3, 5])
        b = pd.Series([24., 12., 8., np.nan], index=[1, 3, 4, 5])
        for month in range(1, 13):
            expected = np.array([12 + month, -4, month, 8, np.nan])
            np.testing.assert_allclose(_blend(a, b, month, True), expected)
            np.testing.assert_allclose(_blend(a, b, month, False), 12 * expected)
        self.assertTrue(np.isnan(_blend(a, b, 12, True).loc[5]))

    def test_year_rollover_and_unit_isolation(self):
        def annual(value: int):
            return pd.DataFrame({k: [float(value)] for k in ['np', 'op', 'tp', 'sales', 'eps', 'roe']})

        inputs = {(lag, year): annual(value) for lag in (0, 3, 6)
                  for year, value in [(2023, 6), (2024, 12), (2025, 24)]}
        mv = {lag: pd.Series([120.]) for lag in (0, 3, 6)}
        real = {'np': pd.Series([3.]), 'sales': pd.Series([3.])}
        args = (20240131, inputs, mv, real, pd.Series([.2]))
        old = _signals(*args, normalize=False, units=False).iloc[0]
        new = _signals(*args, normalize=True, units=True).iloc[0]
        self.assertAlmostEqual(new.etop_est, 13 / 120)
        self.assertAlmostEqual(old.etop_est, 12 * new.etop_est)
        self.assertAlmostEqual(new.epg_est, .1)
        self.assertAlmostEqual(old.epg_est, 10_000 * new.epg_est)
        self.assertAlmostEqual(new.eps_est_pct3m, 0)
        # 90 calendar days earlier is November 2, 2023.
        self.assertAlmostEqual(new.eps_ftm_pct3m, (13 - 11.5) / 11.5)
        self.assertAlmostEqual(new.eps_ftm_pct3m, old.eps_ftm_pct3m)
        self.assertEqual(new.price_potential, old.price_potential)
        inputs[3, 2024].loc[0, 'eps'] = 0.
        self.assertTrue(np.isnan(_signals(*args, normalize=True, units=True).iloc[0].eps_est_pct3m))

    def test_common_ranks_and_coverage(self):
        a = pd.Series([2., 2., np.nan, 0., 1.], index=[3, 1, 4, 5, 2])
        b = pd.Series([4., 1., 5., np.nan, 1.], index=a.index)
        result = _compare(a, b)
        self.assertEqual((result['lost'], result['gained'], result['common'], result['changed']), (1, 1, 3, 2))
        self.assertEqual(result['top_replaced'], 1)
        self.assertEqual(_compare(a, a * 12)['top_replaced'], 0)

    def test_compact_channels_exclude_ineligible_and_keep_valid_zero(self):
        stocks = pd.DataFrame({'list_dt': [1] * 24 + [3], 'delist_dt': [4] * 23 + [2, 4]})
        frame = pd.DataFrame({'etop_est': np.arange(25.), 'epg_est': 0.})
        frame.loc[0, 'epg_est'] = np.nan
        observed = _sequence(frame, 2, stocks)
        self.assertEqual(len(observed), 23)
        self.assertTrue(pd.isna(observed.loc[0, 'epg_est']))
        self.assertEqual(observed.loc[1, 'epg_est'], 0)
        pd.testing.assert_frame_equal(observed, _sequence(frame * [12, 10000], 2, stocks))

    def test_last_field_vs_last_report_and_units(self):
        raw = pd.DataFrame({
            'date': [20250102, 20250103, 20250103, 20250103],
            'secid': [1, 1, 1, 2], 'org_name': ['a', 'a', 'b', 'c'], 'quarter': '2025Q4',
            'op_pr': [9., np.nan, np.nan, np.nan], 'np': [2., 3., 4., 0.], 'eps': [2., 3., 4., 0.],
            'op_rt': 10., 'tp': 8., 'roe': 12.,
        })
        latest = raw.groupby(['secid', 'org_name', 'quarter']).last().reset_index()
        val = pd.DataFrame({'total_share': [10000., 5000.], 'close': [1., 2.],
                            'total_mv': [10000., 10000.]}, index=pd.Index([1, 2], name='secid'))
        summary = pd.DataFrame(_input_stats(raw, latest, val, 20250103)).set_index('field')
        for field in ('carried', 'mixed', 'absent'):
            self.assertEqual(summary.loc['op', field], 1)
        self.assertEqual(summary.loc['np_eps_shares', 'pairs'], 2)
        self.assertEqual(summary.loc['np_eps_shares', 'median'], 1)
        self.assertEqual(summary.loc['mv_close_shares', 'within_5pct'], 2)

    def test_missing_annual_input_reaches_one_year_fallback(self):
        # A zero-imputed forecast prevents the other fiscal year's estimate from being used.
        rows = pd.DataFrame({'secid': [1, 2], 'report_date': [20250422, 20250422],
                             'op_pr': [np.nan, 0.], 'np': 0., 'op_rt': 0., 'tp': 0., 'eps': 0., 'roe': 0.})
        old, valid = _weighted(rows, 20250422)
        following = pd.Series([30000., 30000.], index=[1, 2])
        np.testing.assert_allclose(_blend(old.op, following, 4, True), [10000., 10000.])
        np.testing.assert_allclose(_blend(valid.op, following, 4, True), [30000., 10000.])

    def test_revision_pairs_drop_missing_before_weighting_and_filter_announcements(self):
        raw = pd.DataFrame(dict(secid=1, quarter='2024Q4', org_name=['A'] * 4 + ['B'] * 2,
                                date=[20240501, 20240502, 20240503, 20240629, 20231231, 20240101],
                                np=[2., np.nan, 6., 9., 8., 4.]))
        ann = pd.DataFrame(dict(secid=[1], date=[20240101], anndt=[True])).set_index(['secid', 'date'])
        with (patch.object(DATAVENDOR.IS, 'get_ann_calendar', return_value=ann),
              patch.object(DATAVENDOR.ANALYST, 'get_trailing_reports',
                           return_value=raw.rename(columns={'date': 'report_date'}))):
            independent = _revisions(raw, 20240629)
            # A is +50% today. B is -50% exactly 180 days ago and the only announcement pair.
            np.testing.assert_allclose(independent.loc[1], [.5, 1 / 6, 1 / 6, -.5])
            for name, months in zip(_REVISIONS, (3, 6, 12, 6), strict=True):
                actual = get_npro_adjustment(20240629, months, 'rec', 7 if name.endswith('_anndt') else None)
                self.assertAlmostEqual(actual.loc[1], independent.loc[1, name])
