"""Daily adjusted-return and price-band checks, market exceptions and read-only evidence."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.util.prices import quality

__all__ = []


def _quotes(sid=7, *, factor=1., close=10., ref=10., change=0.):
    return pd.DataFrame(dict(secid=[sid], close=[close], preclose=[ref], adjfactor=[factor],
                             pctchange=[change], status=[1.]))


def _bands(upper=11., lower=9., sid=7):
    return pd.DataFrame(dict(up_limit=[upper], down_limit=[lower]), index=pd.Index([sid], name='secid'))


def _prior(sid=7, *, factor=1., gap=0, established=True):
    return _quotes(sid, factor=factor).assign(date=20251013, gap_sessions=gap, established=established)


class AdjustedJumpTest(TestCase):
    def test_market_move_action_and_exact_boundary_are_quiet(self):
        for close, pct in [(13., 30.), (7., -30.)]:
            today = _quotes(920207, close=close, change=pct)
            self.assertFalse(quality.detect(today, _prior(920207), {}, limits=_bands(13., 7., 920207)))
        valid = _quotes(close=6.5, ref=5., factor=2., change=30.)
        self.assertFalse(quality.detect(valid, _prior(), {7: 20251010}))
        # Low stock prices can legitimately move more than the nominal board percentage.
        low = _quotes(close=.12, ref=.11, change=9.0909)
        self.assertFalse(quality.detect(low, _prior().assign(close=.11), {}, limits=_bands(.12, .10)))

    def test_actual_limits_vary_by_stock_and_day_even_with_matching_returns(self):
        today = _quotes(close=11.5, change=15.)
        for up, down in [(12., 8.), (13., 7.)]:
            self.assertFalse(quality.detect(today, _prior(), {}, limits=_bands(up, down)))
        for up, down in [(11., 9.), (10.5, 9.5)]:
            result = quality.detect(today, _prior(), {}, limits=_bands(up, down))[0]
            self.assertEqual(result['reason'], 'price_limit_breach')
            evidence = result.get('return_check')
            assert evidence is not None
            self.assertEqual(evidence['outside_limits'], ['close', 'reported', 'projected'])
        self.assertFalse(quality.detect(today, _prior(), {}, limits=_bands(99999.99, 0.)))

    def test_small_factor_deviation_inside_limits_and_rounding(self):
        today = _quotes(factor=1.003)
        row = quality.detect(today, _prior(), {}, limits=_bands())[0]
        self.assertEqual(row['reason'], 'factor_discontinuity')
        evidence = row.get('return_check')
        assert evidence is not None and evidence['deviation_pp'] is not None
        self.assertAlmostEqual(evidence['deviation_pp'], .3)
        self.assertFalse(evidence['outside_limits'])
        self.assertFalse(quality.detect(_quotes(factor=1.001), _prior(), {}))
        self.assertFalse(quality.detect(_quotes(factor=1.0002, close=11., change=10.), _prior(), {},
                                        limits=_bands()))

    def test_missing_on_june_27_detected_inside_bse_band(self):
        prior = _prior(920106, factor=1.4056).assign(close=101.99)
        today = _quotes(920106, factor=np.nan, close=113., ref=101.99, change=10.7952)
        pair = pd.DataFrame(dict(previous=[101.99 * 1.4056], current=[113.]), index=[920106])
        row = quality.detect(today, prior, {}, published=pair, limits=_bands(132.58, 71.40, 920106))[0]
        self.assertEqual(row['reason'], 'missing')
        evidence = row.get('return_check')
        assert evidence is not None and evidence['deviation_pp'] is not None
        self.assertAlmostEqual(evidence['deviation_pp'], -31.971085, places=5)
        self.assertEqual(evidence['signal'], 'adjprice_mismatch')
        self.assertAlmostEqual(float(evidence['projected_return'] or 0.), 113. / 101.99 - 1)
        fixed = pair.assign(current=113. * 1.4056)
        resolved = quality.detect(today, prior, {}, published=fixed, limits=_bands(132.58, 71.40, 920106))[0]
        self.assertEqual(resolved['reason'], 'missing')
        self.assertIsNone(resolved.get('return_check'))
        self.assertFalse(evidence['outside_limits'])

    def test_duplicate_and_absent_limit_rows_do_not_hide_deviations(self):
        limits = pd.concat([_bands(), _bands(), _bands(sid=8)]).reset_index()
        with patch.object(quality.DB, 'load', return_value=limits):
            unique = quality._limits(20251014)
        self.assertEqual(unique.index.tolist(), [8])
        self.assertEqual(quality.detect(_quotes(), _prior(), {}, limits=unique)[0]['reason'], 'limit_unavailable')
        self.assertEqual(quality.detect(_quotes(change=2.), _prior(), {}, limits=unique)[0]['reason'], 'quote_mismatch')

    def test_drop_and_recovery_retain_primary_reason_and_evidence(self):
        prior = _prior(600745, factor=2.1499)
        broken = _quotes(600745, close=9., change=-10.)
        rows = quality.detect(broken, prior, {})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['reason'], 'reset_to_one')
        first = rows[0].get('return_check')
        assert first is not None and first['projected_return'] is not None
        self.assertAlmostEqual(first['projected_return'], .9 / 2.1499 - 1)
        self.assertEqual(first['reported_return'], -.1)
        restored = _quotes(600745, close=8.1, ref=9., factor=2.1499, change=-10.)
        later = quality.detect(restored, broken.assign(date=20251014, gap_sessions=0, established=True),
                               {}, history={600745: (20251014, rows[0])})
        self.assertEqual(later[0]['reason'], 'possible_recovery')
        jump = later[0].get('return_check')
        assert jump is not None
        self.assertEqual(jump['signal'], 'factor_discontinuity')
        self.assertEqual(later[0].get('related_date'), 20251014)

    def test_missing_factor_exit_and_code_change_do_not_lose_a_jump(self):
        today = _quotes(302132, factor=5.976)
        with patch.object(quality, 'effective_factors', return_value=pd.Series([2.])) as resolve:
            rows = quality.detect(today, _prior(300114, factor=np.nan), {})
        self.assertEqual(resolve.call_args.args[0].secid.tolist(), [302132])
        self.assertEqual(rows[0]['secid'], 302132)
        self.assertIsNone(rows[0]['previous_factor'])
        jump = rows[0].get('return_check')
        assert jump is not None and jump['projected_return'] is not None
        self.assertEqual(jump['signal'], 'factor_discontinuity')
        self.assertAlmostEqual(jump['projected_return'], 1.988)
        json.dumps(rows, allow_nan=False)

    def test_listing_and_resumption_only_suppress_the_new_screen(self):
        for gap, established, priority in [(0, False, False), (10, True, False), (1, True, False), (0, True, True)]:
            rows = quality.detect(_quotes(), _prior(factor=3., gap=gap, established=established), {})
            self.assertEqual(rows[0]['reason'], 'reset_to_one')
            self.assertEqual('return_check' in rows[0], priority)
        for prior in [_prior().assign(status=0), _prior().assign(volume=0)]:
            self.assertFalse(quality.detect(_quotes(change=5.), prior, {}, limits=_bands()))
        days = np.array([20250924, 20250925, 20250926, 20250929, 20250930, 20251009,
                         20251010, 20251013, 20251014, 20251015, 20251016])
        desc = pd.DataFrame(dict(secid=[7, 8, 9], list_dt=[20250924, 20250925, 20251016]))
        today = pd.concat([_quotes(s) for s in (7, 8, 9)], ignore_index=True)
        with (patch.object(quality.CALENDAR, 'trailing', return_value=days),
              patch.object(quality.DB, 'load', return_value=desc),
              patch.object(quality, 'read_quotes', side_effect=[_quotes(10), today])):
            previous = quality._previous(20251016, today).set_index('secid')
        self.assertEqual(previous.established.to_dict(), {7: True, 8: False})
        self.assertEqual(previous.gap_sessions.to_dict(), {7: 1, 8: 1})

    def test_published_only_jump_and_quote_inconsistency(self):
        prior = _prior()
        pair = pd.DataFrame(dict(previous=[20.], current=[10.]), index=[7])
        rows = quality.detect(_quotes(), prior, {}, published=pair)
        self.assertEqual(rows[0]['reason'], 'adjprice_mismatch')
        jump = rows[0].get('return_check')
        assert jump is not None
        self.assertEqual(jump['published_return'], -.5)
        self.assertEqual(jump['projected_return'], 0.)
        self.assertEqual(quality.detect(_quotes(close=13.), prior, {})[0]['reason'], 'quote_mismatch')

    def test_daily_reads_only_two_panels_and_logs_one_priority_sample(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        days = np.array([20251013, 20251014])
        with (patch.object(quality, 'read_quotes', return_value=_quotes()),
              patch.object(quality, '_previous', return_value=_prior()),
              patch.object(quality, '_implemented', return_value={}),
              patch.object(quality.PATH, 'rslt_custom', root),
              patch.object(quality.CALENDAR, 'trailing', return_value=days),
              patch.object(quality.DB, 'load', side_effect=[_quotes(), _quotes(close=15.), _bands().reset_index()]) as load,
              patch.object(quality.DB, 'save', side_effect=AssertionError),
              patch.object(quality.Logger, 'warning') as warn):
            quality.inspect_date(20251014)
        self.assertEqual([c.args for c in load.call_args_list],
                         [('trade', 'adjprice', 20251013), ('trade', 'adjprice', 20251014),
                          ('trade', 'day_limit', 20251014)])
        warn.assert_called_once()
        self.assertIn('return_alerts=1 outside_limits=1 sample=000007', warn.call_args.args[0])
        report, = root.rglob('*.json')
        self.assertEqual(json.loads(report.read_text())['findings'][0]['return_check']['published_return'], .5)

    def test_missing_panel_does_not_disable_source_review(self):
        with (patch.object(quality, 'read_quotes', return_value=_quotes()),
              patch.object(quality, '_previous', return_value=_prior(factor=2.)),
              patch.object(quality, '_implemented', return_value={}),
              patch.object(quality, '_history', return_value={}),
              patch.object(quality, '_published_pair', side_effect=OSError('missing')),
              patch.object(quality, '_limits', side_effect=OSError('missing')),
              patch.object(quality.Logger, 'warning') as warn, patch.object(quality, '_report') as report):
            quality.inspect_date(20251014)
            self.assertIn('adjprice check incomplete', warn.call_args_list[0].args[0])
            self.assertIn('limit check incomplete', warn.call_args_list[1].args[0])
            self.assertEqual(report.call_args.args[1][0]['return_check']['signal'], 'factor_discontinuity')
