"""Expanding, point-in-time financial priors for the 40-feature Stock JEPA panel."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ['ExpandingRidge', 'RidgeSnapshot', 'SNAPSHOT_SIZE']

_FEATURES = 40
_TARGETS = 8
_HORIZON = 21
SNAPSHOT_SIZE = 2 * _FEATURES + _FEATURES * _TARGETS + _TARGETS


@dataclass(frozen=True)
class RidgeSnapshot:
    """A block's independent feature transform, normalized slopes and log residual scales."""

    count: int
    _mean: Tensor
    _scale: Tensor
    _slopes: Tensor
    _log_scale: Tensor

    def pack(self) -> Tensor:
        """Pack only the inference parameters into a contiguous model buffer."""
        return torch.cat((self._mean, self._scale, self._slopes.flatten(), self._log_scale))

    @classmethod
    def unpack(cls, values: Tensor) -> RidgeSnapshot:
        """View a CPU or CUDA model buffer. The fitting count is unavailable at inference."""
        if values.shape != (SNAPSHOT_SIZE,) or not values.is_floating_point():
            raise ValueError(f'Expected a floating-point Stock JEPA buffer of length {SNAPSHOT_SIZE}')
        mean, scale, slopes, log_scale = values.split((_FEATURES, _FEATURES, _FEATURES * _TARGETS, _TARGETS))
        return cls(0, mean, scale, slopes.view(_FEATURES, _TARGETS), log_scale)

    @torch.no_grad()
    def standardize(self, x: Tensor) -> Tensor:
        """Apply the historical transform, mapping missing and unseen features to zero."""
        if x.shape[-1:] != (_FEATURES,) or not x.is_floating_point():
            raise ValueError('Expected floating-point Stock JEPA descriptors [..., 40]')
        # Zero scale marks a coordinate with no observed fitting values.
        z = (x - self._mean.to(x)) / self._scale.to(x)
        return z.masked_fill_(~torch.isfinite(z), 0.).clamp_(-8., 8.)

    @torch.no_grad()
    def prior(self, x: Tensor) -> Tensor:
        """Return eight standardized forecasts and eight shared log residual scales."""
        if x.ndim != 2:
            raise ValueError('Expected Stock JEPA descriptors [stock, 40]')
        forecasts = (self.standardize(x) @ self._slopes.to(x)).clamp_(-8., 8.)
        return torch.cat((forecasts, self._log_scale.to(x).expand_as(forecasts)), dim=1)


def _targets(log_close: Tensor, ew_log: Tensor) -> Tensor:
    """Use the signal close as the initial peak and EW returns from the next day onward."""
    returns = log_close.diff(dim=1)
    declines = log_close - log_close.cummax(dim=1).values
    targets = []
    for h in (5, _HORIZON):
        total = log_close[:, h] - log_close[:, 0]
        targets.extend((
            total,
            returns[:, :h].std(dim=1, correction=1),
            declines[:, :h + 1].amin(dim=1),
            total - ew_log[:, :h].sum(dim=1),
        ))
    return torch.stack(targets, dim=1)


class ExpandingRidge:
    """Accumulate sufficient statistics for an unpenalized intercept and 40 ridge slopes.

    Each call owns unique origins and includes 21 trailing sessions only as
    outcomes. Callers supply contiguous dates and finish all outcomes strictly
    before the first forecast of the next block. Historical regressors remain
    unclipped so new moments can re-standardize the whole history exactly.
    """

    def __init__(self) -> None:
        width = _FEATURES + _TARGETS
        self._products = torch.zeros(width, width, dtype=torch.float64)
        self._sums = torch.zeros_like(self._products)
        self._counts = torch.zeros_like(self._products)
        self._origin = torch.zeros(width, dtype=torch.float64)

    @property
    def count(self) -> int:
        """Number of eligible stock-days with complete realized paths."""
        return int(self._counts[-1, -1])

    @torch.no_grad()
    def update(self, asset: Tensor, market: Tensor, close: Tensor, ew_log: Tensor, eligible: Tensor) -> None:
        """Add CPU panels [N,T,28], [T,12], [N,T], [T] and an origin mask [N,T]."""
        if (close.ndim != 2 or asset.shape != (*close.shape, 28) or market.shape != (close.shape[1], 12)
                or ew_log.shape != (close.shape[1],) or eligible.shape != close.shape or eligible.dtype != torch.bool
                or any(x.device.type != 'cpu' for x in (asset, market, close, ew_log, eligible))):
            raise ValueError('Expected aligned CPU Stock JEPA panels and a boolean origin mask')
        periods = close.size(1) - _HORIZON
        if periods <= 0:
            return
        ew = ew_log[1:].double().unfold(0, _HORIZON, 1)
        ew_valid = ew.isfinite().all(dim=1)
        # Bound temporary price paths and double-precision descriptor matrices.
        chunk = max(1, 65_536 // periods)
        for start in range(0, len(close), chunk):
            prices = close[start:start + chunk].double()
            observed = prices.isfinite() & (prices > 0)
            valid = observed.unfold(1, _HORIZON + 1, 1).all(dim=2)
            valid &= eligible[start:start + chunk, :periods] & ew_valid
            rows, dates = valid.nonzero(as_tuple=True)
            if not len(rows):
                continue
            paths = prices.log().unfold(1, _HORIZON + 1, 1)[rows, dates]
            targets = _targets(paths, ew[dates])
            self._accumulate(torch.cat((asset[start + rows, dates], market[dates], targets), dim=1))

    def _accumulate(self, values: Tensor) -> None:
        # Shift each column at its first observation to avoid cancellation for
        # nearly constant features. The shift stays fixed for subsequent updates.
        observed = values.isfinite()
        new = (self._counts.diagonal() == 0) & observed.any(dim=0)
        if new.any():
            first = observed[:, new].to(torch.uint8).argmax(dim=0)
            self._origin[new] = values[first, new.nonzero().flatten()]
        values.sub_(self._origin).masked_fill_(~observed, 0.)
        self._products.addmm_(values.T, values)
        if observed.all():
            self._counts.add_(len(values))
            self._sums.add_(values.sum(dim=0)[:, None])
        else:
            mask = observed.double()
            self._counts.addmm_(mask.T, mask)
            self._sums.addmm_(values.T, mask)

    def snapshot(self) -> RidgeSnapshot:
        """Fit alpha=20 from completed history and normalize outputs on that same history."""
        n = self.count
        if not n:
            raise ValueError('Stock JEPA ridge needs completed historical outcomes')
        counts = self._counts.diagonal()
        mean = self._sums.diagonal() / counts.clamp_min(1)
        # For a missing coordinate the centered value is zero. Pairwise sums
        # let every old row use the latest mean without retaining the panel.
        cross = self._sums * mean
        centered = self._products - cross - cross.T + self._counts * torch.outer(mean, mean)
        scale = (centered.diagonal() / counts.clamp_min(1)).clamp_min(1e-12).sqrt()
        sx, sy = scale.split((_FEATURES, _TARGETS))
        xx = centered[:_FEATURES, :_FEATURES] / torch.outer(sx, sx)
        xy = centered[:_FEATURES, _FEATURES:] / sx[:, None]
        yy = centered.diagonal()[_FEATURES:]
        # Centering gives intercept = mean(y). Subtracting it for normalized
        # predictions leaves only the standardized design times the slopes.
        slopes = torch.linalg.solve(xx + 20. * torch.eye(_FEATURES, dtype=xx.dtype), xy)
        residual_ss = yy - (slopes * (2 * xy - xx @ slopes)).sum(dim=0)
        residual_scale = (residual_ss / n).clamp_min(1e-8).sqrt()
        log_scale = (residual_scale / sy).clamp_min(1e-4).log()
        feature_scale = sx.masked_fill(counts[:_FEATURES] == 0, 0.)
        return RidgeSnapshot(n, self._origin[:_FEATURES] + mean[:_FEATURES], feature_scale, slopes / sy, log_scale)
