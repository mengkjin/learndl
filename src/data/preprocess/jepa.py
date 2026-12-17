"""Point-in-time panel ridge forecasts used as financial priors by daily JEPA models."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from src.shared.numeric.basic import forward_fillna

__all__ = ['HISTORY_DAYS', 'FUTURE_DAYS', 'RANK_HISTORY_DAYS', 'RANK_FUTURE_DAYS',
           'PRIOR_DIM', 'fill_history_gaps', 'rolling_prior']

HISTORY_DAYS = 121
FUTURE_DAYS = 21
RANK_HISTORY_DAYS = 41
RANK_FUTURE_DAYS = 11
PRIOR_DIM = 16


def fill_history_gaps(day: Tensor, *, absent: Tensor | None = None) -> None:
    """Fill absent bars on the encoder's private copy using the last close and zero turnover.

    A repeated high/low would invent intraday movement. Keep partial, malformed
    and market-wide gaps invalid. The loader checks the original window endpoints
    and missing fraction independently of this transform.
    """
    if day.ndim != 3 or day.shape[-1] != 6:
        raise ValueError('Expected a JEPA history panel [stocks, dates, 6]')
    missing = day.isnan().all(-1)
    missing = missing & ~missing.all(0)
    if absent is not None:
        missing &= absent
    prices, turnover = day[..., :5], day[..., 5]
    prices.masked_fill_(prices <= 0, torch.nan)
    turnover.masked_fill_(turnover < 0, torch.nan)
    close = forward_fillna(day[..., 1], axis=1)
    prices.copy_(torch.where(missing[..., None], close[..., None], prices))
    turnover.masked_fill_(missing, 0.)


def _features(day: np.ndarray, close: np.ndarray, origin: int) -> np.ndarray:
    """Momentum, risk, candle and turnover features ending at the origin."""
    path = close[:, origin - 20:origin + 1]
    change = np.diff(path, axis=1)
    price = day[:, origin, :5].astype(np.float64)
    turnover = day[:, origin - 19:origin + 1, 5]
    candle = np.log(np.where((price > 0) & np.isfinite(price), price, np.nan))
    activity = np.log1p(np.where((turnover >= 0) & np.isfinite(turnover), turnover, np.nan))
    return np.column_stack((
        change[:, -1], path[:, -1] - path[:, -6], path[:, -1] - path[:, 0],
        change[:, -5:].std(axis=1), change.std(axis=1), path.max(axis=1) - path[:, -1],
        candle[:, 0] - path[:, -2], candle[:, 2] - candle[:, 3], candle[:, 1] - candle[:, 4],
        activity[:, -5:].mean(axis=1), activity.mean(axis=1),
    ))


def _targets(path: np.ndarray) -> np.ndarray:
    """One historical cross section of complete entry-to-exit log-close paths."""
    total = path[:, -1] - path[:, 0]
    market = np.logaddexp.reduce(total) - np.log(len(total))
    drawdown = (np.maximum.accumulate(path, axis=1) - path).max(axis=1)
    return np.column_stack((total, np.diff(path, axis=1).std(axis=1), drawdown, total - market))


def _ridge(x: np.ndarray, y: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Penalise standardized slopes, preserve the intercept and return residual RMS."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    z = ((x - mean) / scale).clip(-5, 5)
    offset = z.mean(axis=0)
    z -= offset
    y_mean = y.mean(axis=0)
    # Normalize the objective per observation so changing market size leaves shrinkage fixed.
    beta = np.linalg.solve(z.T @ z + 0.1 * len(z) * np.eye(z.shape[1]), z.T @ (y - y_mean))
    residual = y - y_mean - z @ beta
    query = ((current - mean) / scale).clip(-5, 5) - offset
    query[~np.isfinite(current).all(axis=1)] = 0
    forecast = y_mean + query @ beta
    forecast[:, 1:3] = forecast[:, 1:3].clip(min=0)
    return forecast, np.sqrt(np.mean(residual ** 2, axis=0))


def rolling_prior(day: Tensor) -> Tensor:
    """Fit at T from the full unfiltered CPU panel [stock, 121, 6] ending at T.

    Inputs are adjusted open, close, high, low, VWAP and free-float turnover.
    Training origins are T-84, T-63, T-42 and T-21. Each horizon uses only
    stocks with valid features there and an observed close path from origin+1
    to origin+1+h. Eligibility at T does not affect earlier cross sections.

    Output is float32 [stock, 16] in percentage points. For h=5 then h=20,
    predict log return, daily population volatility, positive maximum log
    drawdown and log excess over the cohort's equal-weight buy-and-hold return.
    Append the eight corresponding in-sample residual RMS values. Incomplete
    current features get the historical mean, an empty fit gets zeros.
    """
    if day.device.type != 'cpu' or day.ndim != 3 or day.shape[1:] != (HISTORY_DAYS, 6):
        raise ValueError(f'JEPA prior expects a CPU day panel [stock, {HISTORY_DAYS}, 6]')
    panel = day.detach().numpy()
    price = panel[:, :, 1].astype(np.float64)
    close = np.log(np.where((price > 0) & np.isfinite(price), price, np.nan))
    today = HISTORY_DAYS - 1
    current = _features(panel, close, today)
    history = [(t, _features(panel, close, t)) for t in range(today - 4 * FUTURE_DAYS, today, FUTURE_DAYS)]
    result = np.zeros((len(day), PRIOR_DIM), dtype=np.float32)
    for start, horizon in ((0, 5), (4, 20)):
        xs, ys = [], []
        for t, features in history:
            path = close[:, t + 1:t + 2 + horizon]
            valid = np.isfinite(features).all(axis=1) & np.isfinite(path).all(axis=1)
            if valid.any():
                xs.append(features[valid])
                ys.append(_targets(path[valid]))
        if xs:
            forecast, scale = _ridge(np.concatenate(xs), np.concatenate(ys), current)
            result[:, start:start + 4] = 100 * forecast
            result[:, start + 8:start + 12] = 100 * scale
    return torch.from_numpy(result)
