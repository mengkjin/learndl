"""Daily portfolio environment, observations, actions, and episode boundaries."""
from __future__ import annotations

__all__ = [
    'zero_action',
    'EpisodeRange',
    'PortfolioEnv',
]

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .data import PanelData
from .portfolio import PortfolioConstraints, execute_open_close, project_action, select_slots, settle_period
from .risk import execution_risk_args, execution_risk_metrics
from .valuation import holding_valuation_metrics, valuation_context
from .reward import RewardConfig, RewardContext, RewardEvaluator


def zero_action(space: gym.Space, dtype: Any = None) -> np.ndarray:
    """Zero action for a shaped Box. The portfolio env does not use discrete actions."""
    shape = space.shape
    if shape is None:
        raise ValueError('continuous action shape is required')
    if dtype is None:
        return np.zeros(shape)
    return np.zeros(shape, dtype=dtype)


@dataclass(frozen=True)
class EpisodeRange:
    start: int
    end: int

    def validate(self, n_steps: int) -> None:
        if not 0 <= self.start < self.end <= n_steps:
            raise ValueError("episode range must be within the panel")


class PortfolioEnv(gym.Env):
    """Daily portfolio environment with dynamic identities in fixed slots."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        panel: PanelData,
        episode_range: EpisodeRange,
        constraints: PortfolioConstraints | None = None,
        *,
        reward_scale: float = 100.0,
        reward_config: RewardConfig | dict[str, Any] | None = None,
        random_start: bool = False,
        minimum_episode_steps: int = 32,
        observation_version: int = 1,
        record_history: bool = True,
        candidate_cache: tuple[np.ndarray, ...] | None = None,
        cache_observation: bool = True,
    ) -> None:
        super().__init__()
        episode_range.validate(panel.n_steps)
        if observation_version not in (1, 2):
            raise ValueError("unknown observation contract")
        self.observation_version = observation_version
        self.record_history = record_history
        self.candidate_cache = candidate_cache
        self.cache_observation = cache_observation
        self._cached_observation = None
        self.panel = panel
        self.episode_range = episode_range
        self.constraints = constraints or PortfolioConstraints()
        self.constraints.validate()
        self.reward_scale = float(reward_scale)
        self.reward_evaluator = RewardEvaluator(reward_config, self.reward_scale)
        self.random_start = bool(random_start)
        self.minimum_episode_steps = max(1, int(minimum_episode_steps))
        s = self.constraints.max_slots
        f = panel.observation_feature_count
        self.observation_space = spaces.Dict(
            {
                "features": spaces.Box(-np.inf, np.inf, shape=(s, f), dtype=np.float32),
                "alpha": spaces.Box(-np.inf, np.inf, shape=(s,), dtype=np.float32),
                "current_weights": spaces.Box(0.0, 1.0, shape=(s,), dtype=np.float32),
                "present_mask": spaces.Box(0.0, 1.0, shape=(s,), dtype=np.float32),
                "investable_mask": spaces.Box(0.0, 1.0, shape=(s,), dtype=np.float32),
                "account": spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32),
            }
        )
        # SB3 stores Box actions flattened; pairs are restored inside step().
        self.action_space = spaces.Box(-10.0, 10.0, shape=(s * 2,), dtype=np.float32)
        self._time = episode_range.start
        self._episode_end = episode_range.end
        self._weights = np.zeros(panel.n_stocks, dtype=np.float32)
        self._cash = 1.0
        self._nav = 1.0
        self._slots = np.full(s, -1, dtype=np.int64)
        self._present = np.zeros(s, dtype=bool)
        self._can_invest = np.zeros(s, dtype=bool)
        self._slot_alpha = np.zeros(s, dtype=np.float32)
        self.history: list[dict[str, Any]] = []

    def _choose_start(self, options: dict[str, Any] | None) -> int:
        if options and "start_index" in options:
            start = int(options["start_index"])
            if not self.episode_range.start <= start < self.episode_range.end:
                raise ValueError("requested start_index is outside episode range")
            return start
        if not self.random_start:
            return self.episode_range.start
        last = max(self.episode_range.start, self.episode_range.end - self.minimum_episode_steps)
        return int(self.np_random.integers(self.episode_range.start, last + 1))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self._time = self._choose_start(options)
        self._episode_end = self.episode_range.end
        self._weights.fill(0.0)
        self._cash = 1.0
        self._nav = 1.0
        self.history = []
        self._cached_observation = None
        if options and "account_state" in options:
            self.restore_account(options["account_state"])
        obs = self._observation()
        return obs, self._base_info()

    def _alpha_zscore(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = np.zeros_like(values, dtype=np.float32)
        if mask.any():
            active = values[mask].astype(np.float64)
            std = active.std()
            result[mask] = ((active - active.mean()) / max(std, 1e-6)).astype(np.float32)
        return result

    def _observation(self) -> dict[str, np.ndarray]:
        if self.cache_observation and self._cached_observation is not None:
            return {k: v.copy() for k, v in self._cached_observation.items()}
        t = min(self._time, self.episode_range.end - 1)
        self._slots, self._present, self._can_invest = select_slots(
            self.panel.alpha[t],
            self.panel.investable[t],
            self._weights,
            self.panel.stock_ids,
            self.constraints,
            None if self.candidate_cache is None else self.candidate_cache[t],
        )
        s = self.constraints.max_slots
        features = np.zeros((s, self.panel.observation_feature_count), dtype=np.float32)
        alpha = np.zeros(s, dtype=np.float32)
        current = np.zeros(s, dtype=np.float32)
        if self._present.any():
            idx = self._slots[self._present]
            features[self._present] = self.panel.observation_features(t, idx)
            alpha[self._present] = self.panel.alpha[t, idx]
            current[self._present] = self._weights[idx]
        alpha = self._alpha_zscore(alpha, self._can_invest)
        self._slot_alpha = alpha
        remaining = (self.episode_range.end - t) / max(1, self.episode_range.end - self.episode_range.start)
        result = {
            "features": features,
            "alpha": alpha,
            "current_weights": current,
            "present_mask": self._present.astype(np.float32),
            "investable_mask": self._can_invest.astype(np.float32),
            "account": np.asarray([self._cash, remaining if self.observation_version == 1 else 0.], dtype=np.float32),
        }

        if self.cache_observation:
            self._cached_observation = {k: v.copy() for k, v in result.items()}
        return result

    def export_account(self):
        return {"weights": self._weights.copy(), "cash": self._cash, "nav": self._nav,
                "stock_ids": self.panel.stock_ids.copy()}

    def restore_account(self, state):
        if not np.array_equal(state["stock_ids"], self.panel.stock_ids):
            raise ValueError("account security mapping mismatch")
        weights = np.asarray(state["weights"], dtype=np.float32)
        cash, nav = float(state["cash"]), float(state["nav"])
        if weights.shape != (self.panel.n_stocks,) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isfinite([cash, nav]).all() or cash < 0 or nav < 0:
            raise ValueError("invalid account state")
        if not np.isclose(weights.sum() + cash, 1. if nav > 0 else 0., atol=1e-5):
            raise ValueError("account weights/cash do not sum to one (or zero when exhausted)")
        self._weights = weights.copy()
        self._cash, self._nav = cash, nav
        self._cached_observation = None

    def checkpoint_state(self) -> dict:
        """State needed for the next rollout of this environment."""
        return dict(account=self.export_account(), time=self._time, episode_end=self._episode_end,
                    history=self.history, random_state=self.np_random.bit_generator.state)

    def restore_checkpoint_state(self, saved: dict) -> None:
        self.restore_account(saved['account'])
        self._time = saved['time']
        self._episode_end = saved['episode_end']
        self.history = saved['history']
        self.np_random.bit_generator.state = saved['random_state']
        self._observation()

    def _base_info(self) -> dict[str, Any]:
        return {
            "time_index": self._time,
            "decision_date": self.panel.decision_dates[min(self._time, self.panel.n_steps - 1)].item(),
            "nav": self._nav,
            "cash_weight": self._cash,
            "stock_ids": self.panel.stock_ids[self._slots[self._present]].copy(),
        }

    def step(self, action: np.ndarray):
        if self._time >= self._episode_end:
            raise RuntimeError("step called after termination; reset the environment")
        if self._nav == 0:
            raise RuntimeError('episode assets exhausted; reset before stepping')
        decision_observation = {key: value.copy() for key, value in self._observation().items()}
        for value in decision_observation.values():
            value.flags.writeable = False
        old_weights = self._weights.copy()
        slot_alpha = self._slot_alpha.copy()
        slot_ids = np.full(self.constraints.max_slots, np.iinfo(np.int64).max, dtype=np.int64)
        if self._present.any():
            idx = self._slots[self._present]
            slot_ids[self._present] = self.panel.stock_ids[idx]
        slot_weights, target_cash, chosen_slots = project_action(
            action,
            slot_alpha,
            self._can_invest,
            slot_ids,
            self.constraints,
            decision_observation["current_weights"],
        )
        target = np.zeros(self.panel.n_stocks, dtype=np.float32)
        if self._present.any():
            target[self._slots[self._present]] = slot_weights[self._present]
        previous_nav = self._nav
        if self.panel.is_execution_panel:
            execution_dates, overnight, intraday, can_buy, can_sell, valuation_stale = self.panel.execution_arrays()
            execution = execute_open_close(
                self._weights,
                self._cash,
                target,
                overnight[self._time],
                intraday[self._time],
                can_buy[self._time],
                can_sell[self._time],
                fee_rate=self.constraints.total_fee_rate,
                max_holdings=self.constraints.max_holdings,
                max_weight=self.constraints.max_weight,
                stock_ids=self.panel.stock_ids,
                decision_date=int(self.panel.decision_dates[self._time]),
                execution_date=int(execution_dates[self._time]),
                valuation_context=valuation_context(self.panel, self._time),
                **execution_risk_args(self.panel, self._time),
            )
            new_weights = execution.end_weights
            new_cash = execution.end_cash
            nav_multiplier = execution.nav_multiplier
            turnover = execution.turnover
            cost_fraction = execution.cost_fraction
            execution_info = {
                **execution_risk_metrics(self.panel, self._time, execution, previous_nav),
                "execution_date": execution_dates[self._time].item(),
                "overnight_return": execution.overnight_multiplier - 1.0,
                "buy_notional": execution.buy_notional,
                "sell_notional": execution.sell_notional,
                "frozen_holdings": execution.frozen_count,
                "rejected_buys": execution.rejected_buy_count,
                "rejected_sells": execution.rejected_sell_count,
                "stale_valuations": int(np.count_nonzero(valuation_stale[self._time] & (new_weights > 1e-8))),
                **holding_valuation_metrics(self.panel, self._time, new_weights),
            }
        else:
            new_weights, new_cash, nav_multiplier, turnover, cost_fraction = settle_period(
                self._weights,
                target,
                target_cash,
                self.panel.forward_returns[self._time],
                self.constraints.total_fee_rate,
            )
            execution_info = {}
        self._weights = new_weights
        self._cash = float(new_cash)
        self._nav *= nav_multiplier
        fee = previous_nav * cost_fraction
        reward_weights = {
            "current": old_weights.copy(), "target": target.copy(), "end": new_weights.copy(),
        }
        for value in reward_weights.values():
            value.flags.writeable = False
        reward_result = self.reward_evaluator(RewardContext(
            decision_date=int(self.panel.decision_dates[self._time]),
            return_end_date=int(self.panel.return_end_dates[self._time]),
            observation=MappingProxyType(decision_observation),
            current_weights=reward_weights["current"],
            target_weights=reward_weights["target"],
            end_weights=reward_weights["end"],
            end_cash=float(new_cash),
            nav_multiplier=float(nav_multiplier),
            net_return=float(nav_multiplier - 1.0),
            turnover=float(turnover),
            fee_fraction=float(cost_fraction),
            execution=MappingProxyType({
                key: value for key, value in execution_info.items() if isinstance(value, (int, float, np.number))
            }),
        ))
        reward = reward_result.reward
        record = {
            "time_index": self._time,
            "decision_date": self.panel.decision_dates[self._time].item(),
            "return_end_date": self.panel.return_end_dates[self._time].item(),
            "nav": self._nav,
            "period_return": nav_multiplier - 1.0,
            "reward": reward,
            "reward_unscaled": reward / self.reward_scale,
            "turnover": turnover,
            "fee_estimate": fee,
            "base_fee": previous_nav * turnover * self.constraints.fee_rate,
            "extra_cost": previous_nav * turnover * self.constraints.extra_cost_bp * 1e-4,
            "cash_weight": self._cash,
            "holdings": int(np.count_nonzero(self._weights > 1e-8)),
        } | execution_info | {f"reward_component/{key}": value for key, value in reward_result.components.items()}
        if self.record_history:
            record.update({
            "selected_stock_ids": self.panel.stock_ids[self._slots[chosen_slots]].copy(),
            "target_weights": slot_weights[chosen_slots].copy(),
            "held_stock_ids": self.panel.stock_ids[self._weights > 1e-8].copy(),
            "held_weights": self._weights[self._weights > 1e-8].copy(),
            })
            self.history.append(record)
        self._cached_observation = None
        self._time += 1
        terminated = self._time >= self._episode_end or self._nav == 0
        obs = self._observation()
        info = self._base_info() | record
        return obs, reward, terminated, False, info

    @property
    def full_weights(self) -> np.ndarray:
        return self._weights.copy()

    def render(self):
        return self._base_info()
