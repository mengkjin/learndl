"""Causal, price-scale invariant features for MASTER from adjusted daily bars."""
from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = ['DAILY_FEATURES', 'WARMUP', 'daily_features']

_WINDOWS = (5, 20)
WARMUP = max(_WINDOWS)
DAILY_FEATURES = (
    'return', 'gap', 'range', 'close_position', 'close_vs_vwap',
    'log_turnover', 'turnover_change', 'inactive',
    *(f'{name}_{days}' for days in _WINDOWS for name in (
        'momentum', 'volatility', 'efficiency', 'range_position',
        'direction_balance', 'turnover_shock', 'return_turnover_corr', 'inactive_fraction',
    )),
)


def _position(close: Tensor, high: Tensor, low: Tensor) -> Tensor:
    """Close within the range in [-1, 1], with zero for flat or unavailable ranges."""
    valid = (high > low) & (close >= low) & (close <= high)
    distance = torch.where(valid, close - low, 0.)
    width = torch.where(valid, high - low, 1.)
    return 2 * distance / width - valid.to(close.dtype)


def daily_features(day: Tensor) -> Tensor:
    """Map [stock, 20 + T, 6] unnormalized day bars to [stock, T, 24].

    Each token uses only bars through that close. Log-price differences are
    expressed in fixed units (2% daily return, 1% VWAP gap, 3% range).
    turn_fl is already in percentage points. Zero-turnover days count as
    inactive and carry no price signal, even if prices were forward-filled.
    """
    if day.ndim != 3 or day.size(-1) != 6 or day.size(1) <= WARMUP or not day.is_floating_point():
        raise ValueError('MASTER requires floating point day bars [stocks, 20 + T, 6] with T >= 1')
    # Keep small price differences and rolling statistics in at least float32.
    bars = day.float() if day.dtype in (torch.float16, torch.bfloat16) else day
    bars = torch.nan_to_num(bars, nan=0., posinf=0., neginf=0.)
    op, close, high, low, vwap, turn = bars.unbind(-1)
    active = (close > 0) & (turn > 0)
    candle = active & (low > 0) & (high >= close) & (close >= low)
    log_o, log_c, log_h, log_l, log_v = bars[..., :5].clamp_min(torch.finfo(bars.dtype).tiny).log().unbind(-1)
    paired = active[:, 1:] & (close[:, :-1] > 0)
    ret = torch.where(paired, log_c.diff(dim=1) / 0.02, 0.).clamp(-6, 6)
    gap = torch.where(paired & (op[:, 1:] > 0), (log_o[:, 1:] - log_c[:, :-1]) / 0.02, 0.)
    turnover = turn.clamp(0, 200).log1p()
    inactive = (~active).to(bars.dtype)
    high = high.masked_fill(~candle, 0.)
    low = low.masked_fill(~candle, torch.inf)
    t = day.size(1) - WARMUP
    current = torch.where(active[:, -t:], close[:, -t:], 0.)
    features = [
        ret[:, -t:], gap[:, -t:],
        torch.where(candle, (log_h - log_l) / 0.03, 0.)[:, -t:],
        _position(current, high[:, -t:], low[:, -t:]),
        torch.where(active & (vwap > 0), (log_c - log_v) / 0.01, 0.)[:, -t:],
        turnover[:, -t:], turnover.diff(dim=1)[:, -t:], inactive[:, -t:],
    ]
    for days in _WINDOWS:
        # Unfold returns views, so only the requested trailing windows are reduced.
        r = ret.unfold(1, days, 1)[:, -t:]
        u = turnover.unfold(1, days, 1)[:, -t:]
        vol, mean_r = torch.std_mean(r, dim=-1, correction=0)
        dispersion, mean_u = torch.std_mean(u, dim=-1, correction=0)
        cov = ((r - mean_r.unsqueeze(-1)) * (u - mean_u.unsqueeze(-1))).mean(-1)
        corr = cov / (vol * dispersion).clamp_min(1e-6)
        peak = high.unfold(1, days, 1)[:, -t:].amax(-1)
        trough = low.unfold(1, days, 1)[:, -t:].amin(-1)
        features.extend((
            mean_r * math.sqrt(days), vol, mean_r / r.abs().mean(-1).clamp_min(1e-6),
            _position(current, peak, trough), r.sign().mean(-1),
            turnover[:, -t:] - mean_u, corr.clamp(-1, 1),
            inactive.unfold(1, days, 1)[:, -t:].mean(-1),
        ))
    return torch.stack(features, dim=-1).clamp_(-6, 6).to(day.dtype)
