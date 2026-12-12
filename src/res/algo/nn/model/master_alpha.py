"""Qlib Alpha158 and Alpha360 on complete, adjusted OHLCV windows for MASTER.

Column definitions follow pyqlib 0.9.7, qlib/contrib/data/loader.py. Raw
expressions and model-specific scaling are separate so the columns can be
compared directly to Qlib without fitting a processor or loading labels.
"""
from __future__ import annotations

import torch
from torch import Tensor

__all__ = ['ALPHA158', 'ALPHA360', 'alpha158', 'alpha360', 'scale_alpha']

_WINDOWS = (5, 10, 20, 30, 60)
_ROLLING = (
    'ROC', 'MA', 'STD', 'BETA', 'RSQR', 'RESI', 'MAX', 'MIN', 'QTLU', 'QTLD', 'RANK',
    'RSV', 'IMAX', 'IMIN', 'IMXD', 'CORR', 'CORD', 'CNTP', 'CNTN', 'CNTD',
    'SUMP', 'SUMN', 'SUMD', 'VMA', 'VSTD', 'WVMA', 'VSUMP', 'VSUMN', 'VSUMD',
)
ALPHA158 = (
    'KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2',
    'OPEN0', 'HIGH0', 'LOW0', 'VWAP0',
    *(f'{name}{d}' for name in _ROLLING for d in _WINDOWS),
)
ALPHA360 = tuple(
    f'{name}{lag}' for name in ('CLOSE', 'OPEN', 'HIGH', 'LOW', 'VWAP', 'VOLUME')
    for lag in range(59, -1, -1)
)
_EPS = 1e-12
_FLAT = 2e-5  # Qlib's Rsquare and Corr mask near-zero sample standard deviations.


def _bars(day: Tensor, minimum: int) -> Tensor:
    if day.ndim != 3 or day.size(-1) != 6 or day.size(1) < minimum or not day.is_floating_point():
        raise ValueError(f'Expected adjusted [stocks, >= {minimum} days, 6] floating point bars')
    return day.float() if day.dtype in (torch.float16, torch.bfloat16) else day


def alpha360(day: Tensor) -> Tensor:
    """Return [stocks, days - 59, 360], with separate denominators at each close."""
    day = _bars(day, 60)
    # Keep field-major order. Each temporal token uses its own trailing 60 bars.
    price = day[..., [1, 0, 2, 3, 4]].unfold(1, 60, 1)
    volume = day[..., 5].unfold(1, 60, 1)
    normalized = price / day[:, 59:, 1, None, None]
    return torch.cat((normalized.flatten(2), volume / (volume[..., -1:] + _EPS)), dim=-1)


def _corr(x: Tensor, y: Tensor) -> Tensor:
    sx, mx = torch.std_mean(x, dim=-1)
    sy, my = torch.std_mean(y, dim=-1)
    xy = ((x - mx.unsqueeze(-1)) * (y - my.unsqueeze(-1))).sum(-1)
    result = xy / ((x.size(-1) - 1) * sx * sy)
    return result.masked_fill((sx <= _FLAT) | (sy <= _FLAT), torch.nan)


def _direction(delta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    up = delta.clamp_min(0).sum(-1)
    down = (-delta).clamp_min(0).sum(-1)
    total = up + down + _EPS
    return up / total, down / total, (up - down) / total


def _rolling(close: Tensor, high: Tensor, low: Tensor, vol: Tensor, d: int) -> Tensor:
    """One window size for all endpoints. The extra bar supplies lagged changes."""
    c = close[..., 1:]
    v = vol[..., 1:]
    last = c[..., -1]
    price_ratio = c / close[..., :-1]
    volume_ratio = v / vol[..., :-1]
    weighted = (price_ratio - 1).abs() * v
    dc = close.diff(dim=-1)
    up = (dc > 0).to(c.dtype).mean(-1)
    down = (dc < 0).to(c.dtype).mean(-1)
    std, avg = torch.std_mean(c, dim=-1)
    vstd, vavg = torch.std_mean(v, dim=-1)
    # Center the time axis and subtract the last price to avoid cancellation.
    time = torch.arange(d, device=c.device, dtype=c.dtype) - (d - 1) / 2
    ss_time = d * (d * d - 1) / 12
    beta = ((c - last.unsqueeze(-1)) * time).sum(-1) / ss_time
    r2 = beta.square() * ss_time / ((d - 1) * std.square())
    resid = last - avg - (d - 1) / 2 * beta
    peak, imax = high.max(-1)
    trough, imin = low.min(-1)
    # Both linear quantiles share one short sort. Ties use the mean 1-based rank.
    ordered = c.sort(dim=-1).values

    def quantile(percent: int) -> Tensor:
        i, remainder = divmod((d - 1) * percent, 100)
        return torch.lerp(ordered[..., i], ordered[..., i + 1], remainder / 100)

    less = (c < last.unsqueeze(-1)).sum(-1)
    equal = (c == last.unsqueeze(-1)).sum(-1)
    rank = (less + (equal + 1).to(c.dtype) / 2) / d
    return torch.stack((
        close[..., 0] / last, avg / last, std / last, beta / last,
        r2.masked_fill(std <= _FLAT, torch.nan), resid / last,
        peak / last, trough / last, quantile(80) / last, quantile(20) / last,
        rank, (last - trough) / (peak - trough + _EPS),
        (imax + 1).to(c.dtype) / d, (imin + 1).to(c.dtype) / d, (imax - imin).to(c.dtype) / d,
        _corr(c, (v + 1).log()), _corr(price_ratio, (volume_ratio + 1).log()),
        up, down, up - down, *_direction(dc),
        vavg / (v[..., -1] + _EPS), vstd / (v[..., -1] + _EPS),
        weighted.std(-1) / (weighted.mean(-1) + _EPS), *_direction(vol.diff(dim=-1)),
    ), dim=-1)


def alpha158(day: Tensor) -> Tensor:
    """Return [stocks, days - 60, 158] for complete, strictly positive daily bars."""
    day = _bars(day, 61)
    op, close, high, low, vwap, _ = day[:, 60:].unbind(-1)
    body = close - op
    length = high - low
    upper = high - torch.maximum(op, close)
    lower = torch.minimum(op, close) - low
    shift = 2 * close - high - low
    size = length + _EPS
    current = torch.stack((
        body / op, length / op, body / size, upper / op, upper / size,
        lower / op, lower / size, shift / op, shift / size,
        op / close, high / close, low / close, vwap / close,
    ), dim=-1)
    groups = []
    for d in _WINDOWS:
        bars = day[:, 60 - d:].unfold(1, d + 1, 1)
        groups.append(_rolling(bars[:, :, 1], bars[:, :, 2, 1:], bars[:, :, 3, 1:], bars[:, :, 5], d))
    return torch.cat((current, torch.stack(groups, dim=-1).flatten(2)), dim=-1)


def scale_alpha(raw: Tensor) -> Tensor:
    """Robust scaling across the signal-date peers, separately by token and feature."""
    values = raw.movedim(0, -1).contiguous()
    values = values.masked_fill(~torch.isfinite(values), torch.nan)
    centered = values - values.nanmedian(-1, keepdim=True).values
    scale = 1.4826 * centered.abs().nanmedian(-1, keepdim=True).values
    # Discrete columns can have zero MAD even when some stocks differ.
    rms = centered.square().nanmean(-1, keepdim=True).sqrt()
    scale = torch.where(scale > 1e-6, scale, rms.clamp_min(1e-6))
    return (centered / scale).nan_to_num_().clamp_(-3, 3).movedim(-1, 0)
