"""Causal daily descriptors for the full Stock JEPA input and its equal-weight benchmark."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from src.proj import DB

__all__ = [
    'CONTEXT_DAYS', 'HISTORY_DAYS', 'FUTURE_DAYS', 'PRIOR_DIM', 'FEATURE_NAMES', 'GROUP_SIZES',
    'build_features', 'load_benchmark',
]

CONTEXT_DAYS = 126
HISTORY_DAYS = 63 + CONTEXT_DAYS
FUTURE_DAYS = 21
PRIOR_DIM = 16
GROUP_SIZES = (6, 5, 5, 6, 6, 12)
FEATURE_NAMES = (
    'ret_1', 'ret_5', 'ret_21', 'ret_63', 'gap', 'intraday',
    'vol_5', 'vol_21', 'vol_63', 'downside_21', 'parkinson_21',
    'range', 'close_position', 'close_vwap', 'drawdown_21', 'position_63',
    'log_turnover', 'turn_mean_5', 'turn_mean_21', 'turn_cv_21', 'impact_21', 'return_turn_corr_21',
    'excess_1', 'excess_5', 'excess_21', 'beta_63', 'idio_vol_63', 'market_corr_21',
    'ew_ret_1', 'ew_ret_5', 'ew_ret_21', 'ew_vol_21', 'dispersion', 'breadth', 'active_fraction',
    'csi300_ret_1', 'csi300_ret_5', 'csi300_ret_21', 'csi300_ret_63', 'csi300_vol_21',
)


def load_benchmark(dates: np.ndarray) -> Tensor:
    """Align the local CSI 300 closing levels to trading sessions, preserving absent quotes."""
    dates = np.asarray(dates)
    if dates.ndim != 1 or not (dates[1:] > dates[:-1]).all():
        raise ValueError('Expected strictly increasing trading dates')
    if not dates.size:
        return torch.empty(0, dtype=torch.float32)
    frame = DB.load('index_daily', '000300.SH')
    key = 'trade_date' if 'trade_date' in frame else 'date'
    if key not in frame or 'close' not in frame:
        raise ValueError('CSI 300 index_daily needs a trading date and close')
    levels = frame.set_index(frame[key].astype(int))['close']
    levels = levels[levels.index.isin(dates)]
    if not levels.index.is_unique:
        raise ValueError('Duplicate CSI 300 trading date')
    values = levels.reindex(dates).to_numpy(dtype=np.float32, na_value=np.nan)
    return torch.from_numpy(np.where(np.isfinite(values) & (values > 0), values, np.nan))


def _log_price(price: np.ndarray) -> np.ndarray:
    return np.log(np.where(np.isfinite(price) & (price > 0), price, np.nan))


def _lag(x: np.ndarray) -> np.ndarray:
    shifted = np.empty_like(x)
    shifted[..., 0] = np.nan
    shifted[..., 1:] = x[..., :-1]
    return shifted


def _divide(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=np.float64), where=y > 0)


def _sum(x: np.ndarray, days: int) -> np.ndarray:
    """Strict trailing sums in float64. A gap invalidates only the windows that include it."""
    finite = np.isfinite(x)
    count = finite.cumsum(axis=-1, dtype=np.int32)
    total = np.where(finite, x, 0.).cumsum(axis=-1, dtype=np.float64)
    count[..., days:] -= count[..., :-days]
    total[..., days:] -= total[..., :-days]
    total[count < days] = np.nan
    return total


def _std(x: np.ndarray, days: int, mean: np.ndarray) -> np.ndarray:
    second = _sum(x * x, days) / days
    variance = second - mean * mean
    # Constant windows can retain a small positive variance after cumulative
    # subtraction. Do not let that roundoff create spurious betas or correlations.
    return np.sqrt(np.where(variance <= np.maximum(1e-18, 1e-12 * second), 0., variance))


def _extreme(x: np.ndarray, days: int, *, high: bool) -> np.ndarray:
    result = np.full_like(x, np.nan)
    if x.shape[-1] >= days:
        windows = np.lib.stride_tricks.sliding_window_view(x, days, axis=-1)
        result[..., days - 1:] = (windows.max if high else windows.min)(axis=-1)
    return result


def _position(close: np.ndarray, high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Position in the log price range, centered at zero. A flat quoted bar is neutral."""
    position = 2 * _divide(close - low, high - low) - 1
    position[(close == high) & (high == low)] = 0.
    return np.where((low <= close) & (close <= high), position, np.nan)


def _market(day: np.ndarray, benchmark: np.ndarray) -> np.ndarray:
    """Use each day's available pairs before filtering the stock examples or their labels."""
    close = _log_price(day[..., 1].astype(np.float64))
    previous = _lag(close)
    ret = close - previous
    observed = np.isfinite(ret)
    count = observed.sum(axis=0)
    # Daily rebalanced, equal initial capital per name. A quoted flat session
    # contributes a zero, an unobserved close has no observable return.
    ew = np.log1p(_divide(np.nansum(np.expm1(ret), axis=0), count))
    mean = _divide(np.nansum(ret, axis=0), count)
    dispersion = np.sqrt(_divide(np.nansum((ret - mean) ** 2, axis=0), count))
    breadth = _divide(np.nansum(np.sign(ret), axis=0), count)
    turnover = day[..., 5]
    active = observed & np.isfinite(turnover) & (turnover > 0)
    # The denominator includes yesterday's names that lack a quote today.
    fraction = _divide(active.sum(axis=0), np.isfinite(previous).sum(axis=0))
    index = _log_price(benchmark.astype(np.float64))
    csi = index - _lag(index)
    ew21, csi21 = _sum(ew, 21), _sum(csi, 21)
    return np.stack((
        ew, _sum(ew, 5), ew21, _std(ew, 21, ew21 / 21), dispersion, breadth, fraction,
        csi, _sum(csi, 5), csi21, _sum(csi, 63), _std(csi, 21, csi21 / 21),
    ), axis=-1)


def _assets(day: np.ndarray, market: np.ndarray) -> np.ndarray:
    """Compute raw per-security statistics. Returns are logs and turnover is in percentage points."""
    op, close, high, low, vwap = np.moveaxis(_log_price(day[..., :5]), -1, 0)
    previous = _lag(close)
    ret = close - previous
    ret5, ret21, ret63 = (_sum(ret, days) for days in (5, 21, 63))
    vol5 = _std(ret, 5, ret5 / 5)
    vol21 = _std(ret, 21, ret21 / 21)
    vol63 = _std(ret, 63, ret63 / 63)
    downside = np.sqrt(_sum(np.minimum(ret, 0.) ** 2, 21) / 21)
    spread = np.where(high >= low, high - low, np.nan)
    parkinson = np.sqrt(_sum(spread ** 2, 21) / (4 * 21 * np.log(2)))
    drawdown = _extreme(close, 21, high=True) - close
    position = _position(close, _extreme(high, 63, high=True), _extreme(low, 63, high=False))

    raw = day[..., 5]
    turn = np.where(np.isfinite(raw) & (raw >= 0), raw, np.nan)
    mean_turn = _sum(turn, 21) / 21
    std_turn = _std(turn, 21, mean_turn)
    impact = _divide(_sum(np.abs(ret), 21) / 21, mean_turn)
    turn_cov = _sum(ret * turn, 21) / 21 - ret21 / 21 * mean_turn
    turn_corr = _divide(turn_cov, vol21 * std_turn).clip(-1, 1)

    ew, ew5, ew21, ew_vol21 = market[:, :4].T
    mean_ew = _sum(ew, 63) / 63
    ew_vol63 = _std(ew, 63, mean_ew)
    cov63 = _sum(ret * ew, 63) / 63 - ret63 / 63 * mean_ew
    beta = _divide(cov63, ew_vol63 ** 2)
    idio = np.sqrt(np.maximum(vol63 ** 2 - beta * cov63, 0.))
    cov21 = _sum(ret * ew, 21) / 21 - (ret21 / 21) * (ew21 / 21)
    corr = _divide(cov21, vol21 * ew_vol21).clip(-1, 1)
    return np.stack((
        ret, ret5, ret21, ret63, op - previous, close - op,
        vol5, vol21, vol63, downside, parkinson,
        spread, _position(close, high, low), close - vwap, drawdown, position,
        np.log1p(turn), _sum(turn, 5) / 5, mean_turn, _divide(std_turn, mean_turn), impact, turn_corr,
        ret - ew, ret5 - ew5, ret21 - ew21, beta, idio, corr,
    ), axis=-1)


def build_features(day: Tensor, benchmark: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return CPU float32 [N,T,28], [T,12] and [T] equal-weight log returns.

    Pass the unfilled daily grid (open, close, high, low, VWAP, turn_fl) and
    aligned CSI 300 closes. Supply 63 prior sessions when requesting a slice.
    Market columns are shared across stocks. Only each statistic's own window
    must be available. Keep missing values as NaN until the caller applies
    its training-only scaler or exclusion policy.
    """
    if (day.device.type != 'cpu' or day.ndim != 3 or day.shape[-1] != 6
            or benchmark.device.type != 'cpu' or benchmark.shape != (day.shape[1],)):
        raise ValueError('Expected CPU day [stocks, dates, 6] and benchmark [dates]')
    n, t = day.shape[:2]
    bars = day.detach().numpy()
    index = benchmark.detach().numpy()
    asset = np.empty((n, t, sum(GROUP_SIZES[:-1])), dtype=np.float32)
    market = np.empty((t, GROUP_SIZES[-1]), dtype=np.float32)
    for start in range(0, t, 256):
        left, end = max(0, start - 63), min(t, start + 256)
        block = bars[:, left:end]
        state = _market(block, index[left:end])
        market[start:end] = state[start - left:]
        for row in range(0, n, 512):
            stats = _assets(block[row:row + 512].astype(np.float64), state)
            asset[row:row + 512, start:end] = stats[:, start - left:]
    return torch.from_numpy(asset), torch.from_numpy(market), torch.from_numpy(market[:, 0].copy())
