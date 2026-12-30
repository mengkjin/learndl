"""Jointly learn a future equity path representation and its long-only score."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import Tensor, nn

from src.data.preprocess.jepa import RANK_FUTURE_DAYS, RANK_HISTORY_DAYS
from .base import BaseNNModel
from .stock_jepa import _spread_loss

from src.res.algo.registry import NN_DATA_TYPES

__all__ = ['StockJEPARank']


class _WeeklyEncoder(nn.Module):
    """Embed ordered five-session patches, then pool their levels and changes."""

    def __init__(self, width: int):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(5 * 7, width), nn.GELU(), nn.LayerNorm(width))
        self.pool = nn.Sequential(
            nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width),
        )

    def forward(self, day: Tensor) -> Tensor:
        prices = day[..., :5].clamp_min(1e-8).log()
        moves = (prices[:, 1:] - prices[:, :-1, 1:2]) * 50
        # Relative participation avoids passing a stock's turnover level to the score.
        activity = day[..., 5:].clamp_min(1e-8).log()
        relative = activity[:, 1:] - activity[:, 1:].mean(1, keepdim=True)
        features = torch.cat((moves, relative, activity.diff(dim=1)), dim=-1).clamp(-8, 8)
        tokens = self.patch(features.reshape(len(day), -1, 35))
        time = torch.linspace(-1, 1, tokens.size(1), device=day.device, dtype=tokens.dtype)
        trend = (tokens * time[None, :, None]).mean(1)
        return self.pool(torch.cat((tokens[:, -1], tokens.mean(1), trend), dim=-1))


def _residual_target(state: Tensor, history: Tensor, valid: Tensor) -> Tensor:
    """Project out the intercept and two known style proxies on complete paths only."""
    mask = valid[:, None]
    count = mask.sum().clamp_min(1)

    def center(value: Tensor) -> Tensor:
        value = value.float() * mask
        return (value - value.sum(0) / count) * mask

    def remove(value: Tensor, axis: Tensor) -> Tensor:
        # Orthogonal projection also handles a constant or redundant regressor.
        norm = axis.square().sum().clamp_min(1e-8)
        return value - axis * ((axis * value).sum(0) / norm)

    turnover = center(history[:, -20:, 5].mean(1, keepdim=True).clamp_min(1e-8).log())
    returns = history[:, -21:, 1].clamp_min(1e-8).log().diff(dim=1)
    risk = center(returns.std(1, correction=0, keepdim=True).clamp_min(1e-6).log())
    risk = remove(risk, turnover)
    residual = remove(remove(center(state), turnover), risk)
    return residual / (residual.square().sum(0) / count + 1e-4).sqrt()


class StockJEPARank(BaseNNModel):
    """Use only the predicted embedding for return regression and top-stock selection."""

    _default_data_type = NN_DATA_TYPES['stock_jepa_rank']

    def __init__(
        self, input_dim: int, seq_len: int = RANK_HISTORY_DAYS, inday_dim: int = 1,
        hidden_dim: int = 64, num_output: int = 1, dropout: float = 0.1,
        ema_decay: float = 0.99, jepa_weight: float = 0.1, spread_weight: float = 0.02,
    ):
        super().__init__()
        if (input_dim, seq_len, inday_dim, num_output) != (6, RANK_HISTORY_DAYS, 1, 1):
            raise ValueError('stock_jepa_rank requires 41 raw daily rows, six fields and one score')
        if hidden_dim < 2 or not 0 < ema_decay < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid stock_jepa_rank width, EMA decay or dropout')
        if not all(math.isfinite(w) and w >= 0 for w in (jepa_weight, spread_weight)):
            raise ValueError('JEPA loss weights must be finite and nonnegative')
        self.ema_decay = ema_decay
        self.jepa_weight = jepa_weight
        self.spread_weight = spread_weight
        self.encoder = _WeeklyEncoder(hidden_dim)
        self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.readout = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def on_optimizer_step(self) -> None:
        for online, target in zip(self.encoder.parameters(), self.teacher.parameters(), strict=True):
            target.lerp_(online, 1 - self.ema_decay)

    @torch.no_grad()
    def _targets(self, history: Tensor, future: Tensor) -> tuple[Tensor, Tensor]:
        valid = (torch.isfinite(future).all((1, 2)) & (future[..., :5] > 0).all((1, 2))
                 & (future[..., 5] >= 0).all(1))
        state = self.teacher(torch.where(valid[:, None, None], future, 1.))
        return _residual_target(state, history, valid), valid

    def forward_tensor(
        self, x: Tensor, *, jepa_future: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if x.ndim != 3 or x.shape[1:] != (RANK_HISTORY_DAYS, 6):
            raise ValueError('Expected 41 daily rows per stock')
        context = self.encoder(x)
        predicted = self.predictor(context)
        score = self.readout(predicted)
        outputs = {'hidden': predicted}
        if self.training and torch.is_grad_enabled():
            if self.jepa_weight:
                if jepa_future is None or jepa_future.shape != (len(x), RANK_FUTURE_DAYS, 6):
                    raise ValueError('stock_jepa_rank training requires raw T+1 through T+11 bars')
                target, valid = self._targets(x, jepa_future)
                count = valid.sum()
                error = (predicted.float() - target).square().mean(1)
                # No residual degrees of freedom with three or fewer complete stocks.
                outputs['loss_jepa'] = self.jepa_weight * (error * valid).sum() / count.clamp_min(1) * (count > 3)
            if self.spread_weight:
                outputs['loss_spread'] = self.spread_weight * _spread_loss(context)
        return score, outputs
