"""Matched TOP50 counterfactuals and supervised portfolio decisions."""
from __future__ import annotations

__all__ = ['DayMarket', 'Account', 'Ridge', 'Swap', 'HORIZONS', 'intersection', 'replay', 'swap_labels', 'tilt_labels', 'tape_target', 'Position']

from dataclasses import dataclass, replace
from typing import Callable, Literal

import numpy as np
from scipy.stats import rankdata

from .baselines import RobustRanking
from .data import PanelData
from .portfolio import ExecutionResult, PortfolioConstraints, execute_open_close
from .real_data import MARKET_FEATURES
from .risk import execution_risk_args
from .valuation import valuation_context

HORIZONS = (1, 5, 20)
Position = Literal['robust', 'threshold', 'single', 'multi', 'tilt']


def intersection(panel: PanelData) -> PanelData:
    """Construct the T50 intersection without altering the original snapshot."""
    from src.res.portfolio.construction.annual_inputs import AnnualPortfolioInputs

    eligible = panel.investable.copy()
    required = ['st', 'lowprice', 'bse', 'loser', 'warnst']
    with AnnualPortfolioInputs.activate(panel.decision_dates) as reader:
        for i, date in enumerate(panel.decision_dates):
            day = reader._day('membership', int(date))
            if day is None or not set(required).issubset(day.columns) or day[required].isna().any().any():
                raise ValueError(f'T50 membership or exclusions incomplete on {date}')
            members = day.loc[~day[required].any(axis=1), 'secid']
            eligible[i] &= np.isin(panel.stock_ids, members)
            if not eligible[i].any():
                raise ValueError(f'Empty T50 intersection on {date}')
    return replace(panel, investable=eligible)


@dataclass
class Account:
    """Settlement state sufficient to continue the next trading day."""

    weights: np.ndarray
    ages: np.ndarray
    cash: float = 1.0
    nav: float = 1.0
    consecutive_skips: int = 0

    @classmethod
    def empty(cls, n: int) -> Account:
        return cls(np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.int32))

    def update(self, indices: np.ndarray, execution: ExecutionResult) -> None:
        held = execution.end_weights > 1e-10
        still_held = indices[held]
        ages = self.ages[still_held] + 1
        self.ages.fill(0)
        self.ages[still_held] = ages
        self.weights.fill(0)
        self.weights[indices] = execution.end_weights
        self.cash = execution.end_cash
        self.nav *= execution.nav_multiplier


@dataclass(frozen=True)
class Swap:
    """A decision-time candidate, expressed as indices in the panel."""

    old: int
    new: int


@dataclass(frozen=True)
class Ridge:
    """JSON-serializable linear coefficients with frozen training normalization."""

    center: np.ndarray
    spread: np.ndarray
    coefficient: np.ndarray
    intercept: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, penalty: float) -> Ridge:
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
            raise ValueError('Insufficient aligned training observations for ridge')
        center = x.mean(0)
        spread = np.maximum(x.std(0), 1e-8)
        standardized = ((x - center) / spread).clip(-5, 5)
        average = standardized.mean(0)
        features = standardized - average
        coef = np.linalg.solve(features.T @ features + len(x) * penalty * np.eye(x.shape[1]),
                               features.T @ (y - y.mean(0)))
        intercept = y.mean(0) - average @ coef
        scale = np.maximum(np.sqrt(np.mean((standardized @ coef + intercept)**2, axis=0)), 1e-10)
        return cls(center, spread, coef, intercept, scale)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.center) / self.spread).clip(-5, 5) @ self.coefficient + self.intercept

    def tilt(self, x: np.ndarray, amplitude: float) -> np.ndarray:
        return np.tanh(self.predict(x) / self.scale) * amplitude


class DayMarket:
    """Reuse decision-time ranks across branches and settle through the project kernel."""

    def __init__(self, panel: PanelData, constraints: PortfolioConstraints):
        self.panel = panel
        self.constraints = constraints
        self.dates, self.night, self.intraday, self.buy, self.sell, _ = panel.execution_arrays()
        self.rankings = [RobustRanking(panel, i) for i in range(panel.n_steps)]
        self.features = [panel.feature_names.index(name) for name in MARKET_FEATURES
                         if name in panel.feature_names]
        if len(self.features) != 6:
            self.features = list(range(6))
        if panel.features.shape[2] < 6 or panel.industry_codes is None:
            raise ValueError('TOP50 experiments require six market features and industry classifications')
        self.industry = panel.industry_codes
        self.percentile = np.zeros_like(panel.alpha)
        self.pool_features = []
        for i, rank in enumerate(self.rankings):
            r = rankdata(panel.alpha[i, rank.eligible], method='average') / max(len(rank.eligible), 1)
            self.percentile[i, rank.eligible] = r
            values = panel.features[i][rank.eligible][:, self.features]
            self.pool_features.append(np.r_[values.mean(0), values[:, 0].std()] if len(values) else np.zeros(7))

    def target(self, i: int, weights: np.ndarray) -> np.ndarray:
        return self.rankings[i].target(weights, self.constraints)

    def execute(self, i: int, weights: np.ndarray, cash: float, target: np.ndarray, *,
                fixed_priority: bool = False) -> tuple[np.ndarray, ExecutionResult]:
        ix = np.flatnonzero((weights > 0) | (target > 0))
        risks = {key: arr[ix] if arr is not None else None for key, arr in execution_risk_args(self.panel, i).items()}
        buy = self.buy[i, ix]
        if fixed_priority:
            events = risks.get('delisting_event')
            excluded = risks.get('risk_excluded')
            old = weights[ix] > 1e-12
            if events is not None:
                old &= ~events
            allowed = target[ix] > 0
            if excluded is not None:
                allowed &= ~excluded
            if events is not None:
                allowed &= ~events
            held = old & (allowed | ~self.sell[i, ix])
            slots = max(0, self.constraints.max_holdings - int(held.sum()))
            new = np.flatnonzero(~old & allowed & buy)
            if len(new) > slots:
                buy = buy.copy()
                buy[new[slots:]] = False
        ctx = valuation_context(self.panel, i)
        execution = execute_open_close(
            weights[ix], cash, target[ix], self.night[i, ix], self.intraday[i, ix], buy, self.sell[i, ix],
            fee_rate=self.constraints.total_fee_rate, max_holdings=self.constraints.max_holdings,
            max_weight=self.constraints.max_weight, stock_ids=self.panel.stock_ids[ix],
            decision_date=int(self.panel.decision_dates[i]), execution_date=int(self.dates[i]),
            valuation_context={key: arr[ix] for key, arr in ctx.items()} if ctx else None, **risks,
        )
        return ix, execution

    def candidates(self, i: int, weights: np.ndarray, target: np.ndarray) -> list[Swap]:
        """Pair eligible discretionary exits with entries, deterministically at the close."""
        old = np.flatnonzero((weights > 1e-10) & (target == 0) & self.panel.investable[i])
        new = np.flatnonzero((weights <= 1e-10) & (target > 0))
        proposed = [Swap(int(a), int(b)) for a in old for b in new]
        # Preserve all original orders on the first build and pair near the boundary.
        proposed.sort(key=lambda p: (
            self.industry[i, p.old] != self.industry[i, p.new],
            abs(float(self.percentile[i, p.new] - self.percentile[i, p.old])),
            p.old, p.new,
        ))
        picks, _ = self.select(i, target, proposed, limit=self.constraints.max_holdings)
        return picks

    def select(self, i: int, target: np.ndarray, ordered: list[Swap], *, limit: int) -> tuple[list[Swap], np.ndarray]:
        goal = target.copy()
        used = set()
        names = self.industry[i]
        chosen = []
        selected = np.flatnonzero(goal)
        counts = {int(k): int((names[selected] == k).sum()) for k in np.unique(names[selected])}
        baseline = counts.copy()
        for pair in ordered:
            if pair.old in used or pair.new in used:
                continue
            a, b = int(names[pair.old]), int(names[pair.new])
            if a != b and counts.get(a, 0) + 1 > max(int(self.constraints.max_holdings * 0.1), baseline.get(a, 0)):
                continue
            counts[a] = counts.get(a, 0) + 1
            counts[b] -= 1
            goal[pair.old], goal[pair.new] = goal[pair.new], 0
            used.update((pair.old, pair.new))
            chosen.append(pair)
            if len(chosen) == limit:
                break
        return chosen, goal

    def swap_features(self, i: int, account: Account, pair: Swap, target: np.ndarray) -> np.ndarray:
        a, b = pair.old, pair.new
        data = self.panel.features[i]
        industry = self.industry[i]
        rank = self.percentile[i]
        return np.r_[rank[a], rank[b], rank[b] - rank[a],
                     np.log1p(account.ages[a]), account.weights[a], target[b], account.cash,
                     (account.weights[a] + target[b]) * self.constraints.total_fee_rate,
                     industry[a] == industry[b], ((target > 0) & (industry == industry[a])).sum(),
                     data[a, self.features], data[b, self.features], self.pool_features[i]]

    def tilt_features(self, i: int, selected: np.ndarray) -> np.ndarray:
        x = self.panel.features[i][selected][:, self.features].astype(float)
        if not len(selected):
            return np.zeros(22)
        alpha = self.percentile[i, selected].astype(float)
        ranks = _rank_direction(alpha)
        return np.r_[self.pool_features[i], x.mean(0), x[:, 2].std(), alpha.mean(), alpha.std(), ranks @ x]

    def tilt_target(self, i: int, weights: np.ndarray, target: np.ndarray, action: np.ndarray) -> np.ndarray:
        selected = np.flatnonzero(target)
        if len(selected) < 2:
            return target
        x = self.panel.features[i][selected][:, self.features]
        bases = np.stack([_rank_direction(z) for z in (self.percentile[i, selected], -x[:, 3], x[:, 2])])
        drift = np.where(weights[selected] > 0, weights[selected] - target[selected], 0).astype(float)
        drift -= drift.mean()
        d = action[:3] @ bases + action[3] * drift / max(1e-12, np.abs(drift).sum())
        budget = min(0.05, 0.1 * np.abs(target - weights).sum())
        d *= budget / max(1.0, np.abs(action).sum())
        base = target[selected].astype(float)
        limit = min(0.0025, self.constraints.max_weight - base.max(), base.min() * 0.99)
        d *= min(1.0, max(0.0, limit) / max(1e-12, np.abs(d).max()))
        out = target.astype(float)
        out[selected] += d
        return out


def _rank_direction(x: np.ndarray) -> np.ndarray:
    ranks = rankdata(x) - (len(x) + 1) * 0.5
    return ranks / max(1e-12, np.abs(ranks).sum())


def _branch(m: DayMarket, i: int, account: Account, first: np.ndarray, length: int,
            next_target: np.ndarray | None = None) -> np.ndarray:
    weights = account.weights.copy()
    cash, nav = account.cash, 1.0
    result = np.empty(length)
    target = first
    for offset in range(length):
        if offset:
            target = next_target if offset == 1 and next_target is not None else m.target(i + offset, weights)
        ix, fill = m.execute(i + offset, weights, cash, target, fixed_priority=next_target is not None)
        weights.fill(0)
        weights[ix] = fill.end_weights
        cash = fill.end_cash
        nav *= fill.nav_multiplier
        result[offset] = nav
    return result


def swap_labels(m: DayMarket, i: int, account: Account, target: np.ndarray, stop: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Label each matched swap against the same funded control path."""
    length = min(max(HORIZONS), stop - i)
    if length <= 0:
        return []
    candidates = m.candidates(i, account.weights, target)
    if not candidates:
        return []
    control = _branch(m, i, account, target, length)
    rows = []
    for pair in candidates:
        _, goal = m.select(i, target, [pair], limit=1)
        alternate = _branch(m, i, account, goal, length)
        y = np.array([alternate[h - 1] - control[h - 1] if h <= length else np.nan for h in HORIZONS])
        rows.append((m.swap_features(i, account, pair, target), y))
    return rows


def tilt_labels(m: DayMarket, i: int, account: Account, target: np.ndarray, stop: int,
                control_next: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if i + 1 >= stop:
        return None
    ix = np.flatnonzero(target)
    values = []
    for action in np.eye(4):
        plus = m.tilt_target(i, account.weights, target, action)
        minus = m.tilt_target(i, account.weights, target, -action)
        values.append((_branch(m, i, account, plus, 2, control_next)[-1] -
                       _branch(m, i, account, minus, 2, control_next)[-1]) * 0.5)
    return m.tilt_features(i, ix), np.array(values)


def tape_target(row: dict, size: int) -> np.ndarray:
    target = np.zeros(size, dtype=np.float32)
    target[np.asarray(row['target_indices'], dtype=int)] = row['target_weights']
    return target


def replay(m: DayMarket, start: int, stop: int, *, kind: Position = 'robust', model: Ridge | None = None,
           horizon: int = 0, threshold: float = 0, amplitude: float = 0.25,
           fixed_action: np.ndarray | None = None, account: Account | None = None,
           base: list[dict] | None = None,
           receipt: Callable[[int, Account, list[dict]], None] | None = None) -> tuple[list[dict], Account]:
    """Replay a continuous account. A receipt may save progress at safe boundaries."""
    account = account if account is not None else Account.empty(m.panel.n_stocks)
    rows = []
    for i in range(start, stop):
        target = m.target(i, account.weights) if base is None else tape_target(base[i], m.panel.n_stocks)
        goal = target
        picks: list[Swap] = []
        skipped = False
        if kind in ('single', 'multi'):
            if model is None:
                raise ValueError('A fitted swap model is required')
            scored = [(float(model.predict(m.swap_features(i, account, s, target))[horizon]), s)
                      for s in m.candidates(i, account.weights, target)]
            ordered = [s for score, s in sorted(scored, key=lambda row: (-row[0], row[1].old, row[1].new))
                       if score > threshold]
            picks, goal = m.select(i, target, ordered, limit=1 if kind == 'single' else m.constraints.max_holdings)
        elif kind == 'threshold':
            skipped = (account.weights.any() and account.consecutive_skips < 5
                       and np.abs(account.weights - target).sum() < 0.05)
            account.consecutive_skips = account.consecutive_skips + 1 if skipped else 0
            if skipped:
                goal = account.weights.copy()
                goal[~m.panel.investable[i]] = 0
        elif kind == 'tilt':
            if base is None:
                raise ValueError('A fixed robust membership tape is required')
            selected = np.flatnonzero(target)
            action = fixed_action
            if action is None:
                if model is None:
                    raise ValueError('A fitted tilt model is required')
                action = model.tilt(m.tilt_features(i, selected), amplitude)
            goal = m.tilt_target(i, account.weights, target, action)
        ix, fill = m.execute(i, account.weights, account.cash, goal, fixed_priority=kind == 'tilt')
        account.update(ix, fill)
        held = np.flatnonzero(account.weights > 1e-10)
        if kind == 'tilt' and base is not None and not np.array_equal(held, base[i]['held']):
            raise ValueError(f'Tilt changed the holdings on {int(m.dates[i])}')
        rows.append(dict(date=int(m.dates[i]), return_end_date=int(m.dates[i]), period_return=fill.nav_multiplier - 1,
                         nav=account.nav, cost=fill.cost_fraction, turnover=fill.turnover,
                         buy_notional=fill.buy_notional, sell_notional=fill.sell_notional,
                         rejected_buys=fill.rejected_buy_count, rejected_sells=fill.rejected_sell_count,
                         target_indices=np.flatnonzero(target), target_weights=target[target > 0], held=held, skipped=skipped,
                         swaps=[(int(m.panel.stock_ids[s.old]), int(m.panel.stock_ids[s.new]),
                                 bool(account.weights[s.old] > 1e-10), bool(account.weights[s.new] > 1e-10))
                                for s in picks]))
        if receipt is not None:
            receipt(i, account, rows)
    return rows, account
