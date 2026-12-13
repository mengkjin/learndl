"""Checks for matching, frozen validation, and durable TOP50 account receipts."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.proj import CALENDAR, DB
from src.res.rl_experimental.baselines import replay_baseline
from src.res.rl_experimental.data import make_synthetic_panel
from src.res.rl_experimental.handoff import RLPause
from src.res.rl_experimental.portfolio import PortfolioConstraints
from src.res.rl_experimental.top50 import DayMarket, Ridge, replay, swap_labels
from src.res.rl_experimental.top50_study import (
    _full_development, _holdout, _holdout_end, _replay, _snapshot, research_gate,
)


class Top50SupervisedTest(TestCase):
    def market(self):
        p = make_synthetic_panel(n_steps=48, n_stocks=120, n_features=6, seed=42)
        rng = np.random.default_rng(119)
        shape = p.alpha.shape
        dates = np.arange(20250102, 20250102 + p.n_steps)
        p = replace(p, decision_dates=dates, return_end_dates=dates + 1, execution_dates=dates + 1,
                    overnight_returns=rng.normal(0, .01, shape), intraday_returns=rng.normal(0, .02, shape),
                    can_buy=rng.random(shape) > .07, can_sell=rng.random(shape) > .08,
                    valuation_stale=np.zeros(shape, bool), industry_codes=np.tile(np.arange(120) % 12, (48, 1)),
                    risk_excluded=np.zeros(shape, bool), risk_reason=np.zeros(shape, dtype=np.uint8),
                    delisting_event=np.zeros(shape, bool))
        return DayMarket(p, PortfolioConstraints(extra_cost_bp=3))

    def test_baseline_and_zero_tilt_match_on_every_settlement(self):
        m = self.market()
        base, _ = replay(m, 0, 48)
        ref = replay_baseline(m.panel, (0, 48), m.constraints, 'robust_top50')
        zero, _ = replay(m, 0, 48, kind='tilt', fixed_action=np.zeros(4), base=base)
        for key in ('nav', 'period_return', 'turnover'):
            np.testing.assert_allclose([r[key] for r in base], [r[key] for r in ref], atol=1e-12)
            np.testing.assert_allclose([r[key] for r in zero], [r[key] for r in ref], atol=1e-12)

    def test_candidates_and_features_ignore_next_open_and_labels_stop_at_segment(self):
        m = self.market()
        _, account = replay(m, 0, 6)
        goal = m.target(6, account.weights)
        pairs = m.candidates(6, account.weights, goal)
        self.assertGreater(len(pairs), 0)
        features = [m.swap_features(6, account, s, goal) for s in pairs]
        m.buy[6] = False
        m.sell[6] = False
        self.assertEqual(m.candidates(6, account.weights, goal), pairs)
        np.testing.assert_array_equal([m.swap_features(6, account, s, goal) for s in pairs], features)
        rows = swap_labels(m, 6, account, goal, 7)
        self.assertEqual(len(rows), len(pairs))
        for _, y in rows:
            np.testing.assert_allclose(y, [0, np.nan, np.nan], atol=1e-14)
        self.assertEqual(len({sid for p in pairs for sid in (p.old, p.new)}), 2 * len(pairs))

    def test_paused_account_restarts_without_replaying_settlements(self):
        m = self.market()
        x = np.linspace(-1, 1, 290).reshape(10, 29)
        model = Ridge.fit(x, np.ones((10, 3)), 1)
        expected, end = replay(m, 0, 48, kind='multi', model=model)
        calls = 0

        def pause():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RLPause({'kind': 'training_priority', 'priority': 'idle'})

        with TemporaryDirectory() as folder:
            with patch('src.res.rl_experimental.top50_study.check_priority', side_effect=pause):
                with self.assertRaises(RLPause):
                    _replay(m, Path(folder), 'same', 'multi', 48, kind='multi', model=model)
            rows, result = _replay(m, Path(folder), 'same', 'multi', 48, kind='multi', model=model)
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                _replay(m, Path(folder), 'changed', 'multi', 48, kind='multi', model=model)
        self.assertEqual([r['date'] for r in rows], [r['date'] for r in expected])
        np.testing.assert_array_equal([r['nav'] for r in rows], [r['nav'] for r in expected])
        np.testing.assert_array_equal(result.weights, end.weights)

    def test_all_twelve_quarters_with_missing_sessions_do_not_unlock_holdout(self):
        dates = np.asarray(CALENDAR.range(20230101, 20251231, 'td', until_today=False))[1:]
        self.assertTrue(_full_development(dates))
        for truncated in (dates[1:], dates[:-1], np.delete(dates, 100)):
            self.assertFalse(_full_development(truncated))

    def test_preparation_cannot_read_the_next_research_period(self):
        with TemporaryDirectory() as tmp, patch('src.res.rl_experimental.top50_study.prepare_real_data') as prepare:
            for name, end in (('valid', 20221230), ('development', 20251231)):
                with self.assertRaisesRegex(ValueError, 'settlement'):
                    _snapshot({}, name, Path(tmp), end - 10, end)
            prepare.assert_not_called()

    def test_short_holdout_can_retry_and_uses_the_declared_signal_source(self):
        days = np.asarray(CALENDAR.range(20251231, 20260112, 'td', until_today=False))
        config = {'alpha': 'factor@signal@score'}
        previous = self.market().panel
        previous.return_end_dates[-1] = days[0]
        with TemporaryDirectory() as tmp, patch.object(CALENDAR, 'today', return_value=days[3]), \
                patch.object(DB, 'dates', return_value=days) as dates:
            self.assertEqual(_holdout_end(config, int(days[0])), days[2])
            dates.assert_any_call('stock_factor', 'signal')
            result, _ = _holdout(config, Path(tmp), previous, previous.n_steps, {}, {}, ['single'], {})
            self.assertEqual(result['status'], 'data_unavailable')
            self.assertFalse((Path(tmp) / 'holdout-span.json').exists())
            self.assertFalse((Path(tmp) / 'panels').exists())

    def test_gate_requires_complete_years_and_all_checks(self):
        ref = dict(net=.2, turnover=.13, drawdown=-.2,
                   yearly={str(y): {'return': .06, 'turnover': .13} for y in range(2023, 2026)})
        own = dict(net=.22, turnover=.14, drawdown=-.21,
                   yearly={str(y): {'return': .07, 'turnover': .14} for y in range(2023, 2026)})
        primary = dict(delta_pp=2, own=own, reference=ref)
        self.assertTrue(research_gate(primary, {'delta_pp': 0.1}, True)['passed'])
        self.assertFalse(research_gate(primary, {'delta_pp': 0}, True)['passed'])
        self.assertFalse(research_gate(primary, {'delta_pp': 0.1}, False)['passed'])

    def test_ppo_pause_restores_rollout_account_and_optimizer(self):
        from src.res.rl_experimental import training
        from src.res.rl_experimental.handoff import RLPause

        panel = make_synthetic_panel(n_steps=60, n_stocks=55, n_features=6, seed=13)
        config = training.ExperimentConfig(total_timesteps=24, n_envs=1, rollout_steps=8,
                                           batch_size=4, update_epochs=1, train_end_date=20200101,
                                           valid_end_date=20210101, device='cpu', hidden_dim=8)
        split = {'train': (0, 32), 'valid': (32, 46), 'test': (46, 60)}
        checks = 0

        def pause(save=None):
            nonlocal checks
            checks += 1
            if checks == 2:
                self.assertIsNotNone(save)
                if save is not None:
                    save()
                raise RLPause({'kind': 'training_priority', 'priority': 'idle'})

        with TemporaryDirectory() as folder:
            expected = training.train_experiment(panel, Path(folder) / 'continuous', config, splits=split)
            with patch.object(training, 'check_priority', side_effect=pause):
                with self.assertRaises(RLPause):
                    training.train_experiment(panel, Path(folder) / 'paused', config, splits=split)
            self.assertTrue((Path(folder) / 'paused' / 'paused_fit.zip').is_file())
            actual = training.train_experiment(panel, Path(folder) / 'paused', config, splits=split)
        for key in ('parameter_change_l2', 'actual_timesteps', 'completed_updates', 'best_update', 'test'):
            self.assertEqual(actual[key], expected[key], key)
