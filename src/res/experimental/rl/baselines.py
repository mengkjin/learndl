"""Portfolio baselines, replay histories, and evaluation metrics for RL experiments."""
from __future__ import annotations

__all__ = [
    'BaselineKind',
    'write_history',
    'history_metrics',
    'project_robust_target',
    'RobustRanking',
    'replay_baseline',
]

import csv
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .data import PanelData
from .portfolio import PortfolioConstraints, execute_open_close, settle_period
from .risk import execution_risk_args, execution_risk_metrics
from .valuation import holding_valuation_metrics, valuation_context


BaselineKind = Literal["alpha_equal_weight", "robust_top50"]


def _json_default(value: object):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        for row in history:
            writer.writerow({
                key: json.dumps(value, default=_json_default) if isinstance(value, (list, np.ndarray)) else value
                for key, value in row.items()
            })


def _as_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, np.generic):
        scalar = value.item()
        if isinstance(scalar, (int, float)):
            return float(scalar)
    raise TypeError(f"expected a number, got {type(value).__name__}")


def history_metrics(history: list[dict[str, Any]]) -> dict[str, float]:
    if not history:
        return {"total_return": 0.0, "annualized_volatility": 0.0, "max_drawdown": 0.0, "mean_turnover": 0.0}
    nav = np.asarray([_as_float(row["nav"]) for row in history])
    returns = np.asarray([_as_float(row["period_return"]) for row in history])
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))
    drawdown = np.concatenate([[1.0], nav]) / peak - 1.0
    metrics = {
        "total_return": float(nav[-1] - 1.0),
        "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "mean_turnover": float(np.mean([_as_float(row["turnover"]) for row in history])),
        "final_nav": float(nav[-1]),
        "total_fees": float(np.sum([_as_float(row.get("fee_estimate", 0.0)) for row in history])),
    }
    metrics.update({
        'total_base_fees': float(sum(_as_float(row.get('base_fee', 0)) for row in history)),
        'total_extra_cost': float(sum(_as_float(row.get('extra_cost', 0)) for row in history)),
        'total_delisting_loss': float(sum(_as_float(row.get('delisting_loss', 0)) for row in history)),
        'delisting_events': float(sum(_as_float(row.get('delisting_events', 0)) for row in history)),
        'assets_exhausted': float(nav[-1] == 0),
    })
    if "frozen_holdings" in history[0]:
        metrics["mean_frozen_holdings"] = float(np.mean([_as_float(row["frozen_holdings"]) for row in history]))
        metrics["rejected_orders"] = float(
            np.sum([_as_float(row["rejected_buys"]) + _as_float(row["rejected_sells"]) for row in history])
        )
    return metrics


def _equal_weight_target(panel: PanelData, time_index: int, constraints: PortfolioConstraints) -> np.ndarray:
    eligible = np.flatnonzero(panel.investable[time_index])
    order = np.lexsort((panel.stock_ids[eligible], -panel.alpha[time_index, eligible]))
    chosen = eligible[order[: constraints.max_holdings]]
    target = np.zeros(panel.n_stocks, dtype=np.float32)
    if chosen.size:
        allocation = min(constraints.max_weight, 1.0 / chosen.size)
        target[chosen] = allocation
    return target


class RobustRanking:
    """Precompute one day's score ordering for repeated counterfactual portfolios."""

    def __init__(self, panel: PanelData, time_index: int):
        eligible = np.flatnonzero(panel.investable[time_index])
        alpha = panel.alpha[time_index, eligible]
        ids = panel.stock_ids[eligible]
        descending = np.lexsort((ids, -alpha))
        ascending = np.lexsort((ids, alpha))
        fields = panel.industry_codes
        industry = fields[time_index, eligible] if fields is not None else np.full(len(eligible), -1)
        self.n_stocks = panel.n_stocks
        self.eligible = eligible[descending]
        _, self.industry = np.unique(industry[descending], return_inverse=True)
        rank = np.empty(len(eligible), dtype=float)
        if len(eligible):
            rank[ascending] = (np.arange(len(eligible)) + 1) / len(eligible)
        self.rank = rank[descending]
        self.industry_rank = np.empty(len(eligible), dtype=int)
        for code in np.unique(self.industry):
            members = np.flatnonzero(self.industry == code)
            self.industry_rank[members] = np.arange(1, len(members) + 1)

    def target(self, current_weights: np.ndarray, constraints: PortfolioConstraints) -> np.ndarray:
        """Calculate the original robust rule for the supplied actual holdings."""
        selected = current_weights[self.eligible] > 1e-10
        buffered = (self.rank >= 0.8) | ((np.cumsum(selected) <= 0.9 * constraints.max_holdings) & (self.rank >= 0.5))
        stay = selected & buffered
        counts = np.bincount(self.industry[stay], minlength=int(self.industry.max()) + 1 if self.industry.size else 0)
        entry_ok = ~stay & (self.industry_rank < constraints.max_holdings * 0.1 - counts[self.industry])
        entry = np.flatnonzero(entry_ok)[:max(0, constraints.max_holdings - int(stay.sum()))]
        chosen = self.eligible[np.r_[np.flatnonzero(stay), entry]]
        target = np.zeros(self.n_stocks, dtype=np.float32)
        if chosen.size:
            target[chosen] = min(constraints.max_weight, 1.0 / chosen.size)
        return target


def _robust_target(
    panel: PanelData,
    time_index: int,
    current_weights: np.ndarray,
    constraints: PortfolioConstraints,
) -> np.ndarray:
    """Dependency-free translation of the project's robust top-stock rule."""
    return RobustRanking(panel, time_index).target(current_weights, constraints)


def project_robust_target(
    panel: PanelData,
    time_index: int,
    current_weights: np.ndarray,
    constraints: PortfolioConstraints,
) -> np.ndarray:
    """Reference wrapper used to check the translation against learndl."""
    from src.res.portfolio.construction.generator.top import TopStocksPortfolioCreator
    from src.res.core.alpha import Amodel
    from src.res.portfolio import Port

    date = int(panel.decision_dates[time_index])
    eligible = panel.investable[time_index]
    alpha = Amodel(date, panel.alpha[time_index, eligible].astype(float), panel.stock_ids[eligible], "rl_snapshot_alpha")
    held = current_weights > 1e-10
    initial = Port.create(panel.stock_ids[held], current_weights[held], date=date, name="rl_actual_holdings")
    creator = TopStocksPortfolioCreator(
        "rl_robust_top50",
        n_best=constraints.max_holdings,
        turn_control=0.1,
        buffer_zone=0.8,
        no_zone=0.5,
        indus_control=0.1,
        vb_level="never",
    )
    result = creator.create(date, alpha, benchmark=None, init_port=initial).port
    target = np.zeros(panel.n_stocks, dtype=np.float32)
    if result and not result.port.empty:
        positions = np.searchsorted(panel.stock_ids, result.secid)
        valid = (positions < panel.n_stocks) & (panel.stock_ids[np.minimum(positions, panel.n_stocks - 1)] == result.secid)
        target[positions[valid]] = np.minimum(result.weight[valid], constraints.max_weight)
    return target


def replay_baseline(
    panel: PanelData,
    interval: tuple[int, int],
    constraints: PortfolioConstraints,
    kind: BaselineKind,
    *, account_state: dict | None = None,
) -> list[dict[str, Any]]:
    """Replay a baseline through the same accounting kernel as the RL agent."""
    start, end = interval
    weights = np.zeros(panel.n_stocks, dtype=np.float32)
    cash = 1.0
    nav = 1.0
    history: list[dict[str, Any]] = []
    if account_state is not None:
        if not np.array_equal(account_state["stock_ids"], panel.stock_ids):
            raise ValueError("account security mapping mismatch")
        weights = np.asarray(account_state["weights"], dtype=np.float32).copy()
        cash, nav = float(account_state["cash"]), float(account_state["nav"])
    execution = panel.execution_arrays() if panel.is_execution_panel else None
    for time_index in range(start, end):
        if nav == 0:
            break
        if kind == "alpha_equal_weight":
            target = _equal_weight_target(panel, time_index, constraints)
        elif kind == "robust_top50":
            target = _robust_target(panel, time_index, weights, constraints)
        else:
            raise ValueError(f"unknown baseline: {kind}")

        previous_nav = nav
        if execution is not None:
            execution_dates, overnight, intraday, can_buy, can_sell, valuation_stale = execution
            filled = execute_open_close(
                weights,
                cash,
                target,
                overnight[time_index],
                intraday[time_index],
                can_buy[time_index],
                can_sell[time_index],
                fee_rate=constraints.total_fee_rate,
                max_holdings=constraints.max_holdings,
                max_weight=constraints.max_weight,
                stock_ids=panel.stock_ids,
                decision_date=int(panel.decision_dates[time_index]),
                execution_date=int(execution_dates[time_index]),
                valuation_context=valuation_context(panel, time_index),
                **execution_risk_args(panel, time_index),
            )
            weights, cash = filled.end_weights, filled.end_cash
            multiplier, turnover, cost = filled.nav_multiplier, filled.turnover, filled.cost_fraction
            extra = {
                **execution_risk_metrics(panel, time_index, filled, previous_nav),
                "execution_date": int(execution_dates[time_index]),
                "overnight_return": filled.overnight_multiplier - 1.0,
                "buy_notional": filled.buy_notional,
                "sell_notional": filled.sell_notional,
                "frozen_holdings": filled.frozen_count,
                "rejected_buys": filled.rejected_buy_count,
                "rejected_sells": filled.rejected_sell_count,
                "stale_valuations": int(np.count_nonzero(valuation_stale[time_index] & (weights > 1e-8))),
                **holding_valuation_metrics(panel, time_index, weights),
            }
        else:
            target_cash = max(0.0, 1.0 - float(target.sum()))
            weights, cash, multiplier, turnover, cost = settle_period(
                weights, target, target_cash, panel.forward_returns[time_index], constraints.total_fee_rate
            )
            extra = {}
        nav *= multiplier
        held = weights > 1e-8
        history.append(
            {
                "time_index": time_index,
                "decision_date": int(panel.decision_dates[time_index]),
                "return_end_date": int(panel.return_end_dates[time_index]),
                "nav": nav,
                "period_return": multiplier - 1.0,
                "turnover": turnover,
                "fee_estimate": previous_nav * cost,
                "base_fee": previous_nav * turnover * constraints.fee_rate,
                "extra_cost": previous_nav * turnover * constraints.extra_cost_bp * 1e-4,
                "cash_weight": cash,
                "holdings": int(held.sum()),
                "held_stock_ids": panel.stock_ids[held].copy(),
                "held_weights": weights[held].copy(),
            }
            | extra
        )
        if nav == 0:
            break
    if account_state is not None:
        account_state.update(weights=weights, cash=cash, nav=nav)
    return history
