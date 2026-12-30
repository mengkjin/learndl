"""Predict equity path embeddings from daily history, optionally relative to a ridge prior."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data.preprocess.jepa import FUTURE_DAYS, HISTORY_DAYS, PRIOR_DIM
from .base import BaseNNModel

from src.res.algo.registry import NN_DATA_TYPES

__all__ = ['StockJEPA']


class _PathEncoder(nn.Module):
    """Encode consecutive five-return patches with a shared, unidirectional GRU."""

    def __init__(self, width: int):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(5 * 7, width), nn.GELU(), nn.LayerNorm(width))
        self.gru = nn.GRU(width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, day: Tensor) -> Tensor:
        # All five prices are adjusted. Use only the preceding close as numeraire.
        price = day[..., :5].clamp_min(1e-8).log()
        relative = ((price[:, 1:] - price[:, :-1, 1:2]) * 50).clamp(-10, 10)
        turnover = day[..., 5:].clamp_min(0).log1p()
        features = torch.cat((relative, turnover[:, 1:], turnover.diff(dim=1)), dim=-1)
        patches = self.patch(features.reshape(len(day), -1, 5 * 7))
        states, _ = self.gru(patches)
        return self.norm(states)


def _spread_loss(context: Tensor) -> Tensor:
    """Penalize constant and duplicate latent coordinates across a single date."""
    centered = context.float() - context.float().mean(dim=0)
    cov = centered.T @ centered / len(context)
    std = (cov.diagonal() + 1e-4).sqrt()
    corr = cov / (std[:, None] * std[None, :])
    off_diag = corr - torch.diag_embed(corr.diagonal())
    return F.relu(0.5 - std).mean() + off_diag.square().mean()


def _masked_mse(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    # Normalize the two horizons independently so a missing late row cannot
    # censor a complete early path. A singleton has no cross-sectional signal.
    count = valid.sum(0)
    error = (prediction - target).square().mean(-1)
    by_horizon = (error * valid).sum(0) / count.clamp_min(1)
    return (by_horizon * (count > 1)).mean()


class StockJEPA(BaseNNModel):
    """Daily single-date JEPA experiments with an isolated return probe.

    'direct' predicts a future embedding without a prior. 'anchor' predicts
    its deviation from an EMA prior projection. 'dual' does so at 5 and 20
    sessions. 'no_revision' masks the revision for a matched probe ablation.
    'supervised' fits the same temporal backbone directly to returns.
    """

    _default_data_type = NN_DATA_TYPES['stock_jepa']

    def __init__(
        self, input_dim: int, seq_len: int = HISTORY_DAYS, inday_dim: int = 1,
        hidden_dim: int = 64, variant: str = 'anchor', dropout: float = 0.1,
        ema_decay: float = 0.99, spread_weight: float = 0.1, num_output: int = 1,
    ):
        super().__init__()
        if (input_dim, seq_len, inday_dim, num_output) != (6, HISTORY_DAYS, 1, 1):
            raise ValueError('stock_jepa expects adjusted daily OHLC, VWAP, turnover and one score')
        if variant not in ('direct', 'anchor', 'dual', 'no_revision', 'supervised'):
            raise ValueError(f'Unknown stock_jepa variant: {variant}')
        if not 0 < ema_decay < 1 or not math.isfinite(spread_weight) or spread_weight <= 0:
            raise ValueError('Expected 0 < ema_decay < 1 and a positive finite spread_weight')
        if hidden_dim < 2:
            raise ValueError('Expected at least two latent dimensions')
        self.variant = variant
        self.ema_decay = ema_decay
        self.spread_weight = spread_weight
        self.encoder = _PathEncoder(hidden_dim)
        self.teacher = None
        self.mapper = None
        self.ema_mapper = None
        self.revision = None
        probe_dim = hidden_dim
        if variant != 'supervised':
            self.teacher = deepcopy(self.encoder).requires_grad_(False).eval()
            latent_size = hidden_dim * (2 if variant == 'dual' else 1)
            conditioning = 0
            if variant != 'direct':
                self.mapper = nn.Sequential(
                    nn.Linear(PRIOR_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_size)
                )
                self.ema_mapper = deepcopy(self.mapper).requires_grad_(False).eval()
                conditioning = latent_size
                probe_dim = PRIOR_DIM + 2 * latent_size
            self.revision = nn.Sequential(
                nn.Linear(hidden_dim + conditioning, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_size)
            )
        self.probe = nn.Sequential(
            nn.Linear(probe_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def train(self, mode: bool = True):
        super().train(mode)
        for target in (self.teacher, self.ema_mapper):
            if target is not None:
                target.eval()
        return self

    @torch.no_grad()
    def on_optimizer_step(self) -> None:
        """Update both teachers once per completed optimizer step, never on a forward."""
        for online, target in ((self.encoder, self.teacher), (self.mapper, self.ema_mapper)):
            if online is not None and target is not None:
                for src, dst in zip(online.parameters(), target.parameters(), strict=True):
                    dst.lerp_(src, 1. - self.ema_decay)

    @torch.no_grad()
    def _targets(self, future: Tensor) -> tuple[Tensor, Tensor]:
        """Standardize EMA states over observed stocks only, independently per horizon."""
        assert self.teacher is not None
        good = (torch.isfinite(future).all(-1) & (future[..., :5] > 0).all(-1) & (future[..., 5] >= 0))
        clean = torch.where(good.unsqueeze(-1), future, 1.)
        states = self.teacher(clean)
        horizons = (5, 20) if self.variant == 'dual' else (20,)
        z = torch.stack([states[:, h // 5 - 1] for h in horizons], dim=1).float()
        valid = torch.stack([good[:, :h + 1].all(dim=1) for h in horizons], dim=1)
        weight = valid.unsqueeze(-1)
        count = weight.sum(0).clamp_min(1)
        centered = (z - (z * weight).sum(0) / count) * weight
        scale = (centered.square().sum(0) / count + 1e-4).sqrt()
        return (centered / scale).clamp(-4, 4), valid

    def forward_tensor(
        self, x: Tensor, *, jepa_prior: Tensor | None = None, jepa_future: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if x.ndim != 3 or x.shape[1:] != (HISTORY_DAYS, 6):
            raise ValueError('Expected one 121-session adjusted daily history per stock')
        context = self.encoder(x)[:, -1]
        if self.revision is None:
            return self.probe(context), {'hidden': context}

        prior = anchor = None
        condition = context
        if self.ema_mapper is not None:
            if jepa_prior is None or jepa_prior.shape != (len(x), PRIOR_DIM):
                raise ValueError('Expected one 16-coordinate financial prior per stock')
            prior = torch.asinh(jepa_prior.detach())
            anchor = self.ema_mapper(prior).detach()
            condition = torch.cat((context, anchor), dim=1)
        revision = self.revision(condition)
        # Probe gradients cannot reshape the representation. In particular, no
        # realized future or label can enter the score or the exported hidden state.
        hidden = revision.detach()
        if anchor is not None and prior is not None:
            if self.variant == 'no_revision':
                hidden = torch.zeros_like(hidden)
            hidden = torch.cat((prior, anchor, hidden), dim=1)
        score = self.probe(hidden)
        outputs = {'hidden': hidden}
        if self.training and torch.is_grad_enabled():
            if jepa_future is None or jepa_future.shape != (len(x), FUTURE_DAYS, 6):
                raise ValueError('JEPA training requires the T+1 through T+21 target path')
            target, valid = self._targets(jepa_future)
            if self.mapper is not None and anchor is not None and prior is not None:
                online = self.mapper(prior).reshape_as(target)
                outputs['loss_anchor'] = _masked_mse(online, target, valid)
                target = target - anchor.reshape_as(target)
            outputs['loss_revision'] = _masked_mse(revision.reshape_as(target), target, valid)
            outputs['loss_spread'] = self.spread_weight * _spread_loss(context)
        return score, outputs
