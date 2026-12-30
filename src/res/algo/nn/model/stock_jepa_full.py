"""Prior-anchored, masked daily path prediction with a separate frozen-feature readout."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data.preprocess.jepa_full import (
    CONTEXT_DAYS, FEATURE_NAMES, FUTURE_DAYS, GROUP_SIZES, HISTORY_DAYS, PRIOR_DIM,
)
from src.data.preprocess.jepa_ridge import SNAPSHOT_SIZE, RidgeSnapshot
from src.res.algo.nn.phase import PhaseSpec, TrainingPhaseMixin
from src.shared.numeric.metric import mse

from .base import BaseNNModel

from src.res.algo.registry import NN_DATA_TYPES

__all__ = ['StockJEPAFull']

_PATCH = 7
_FEATURES = len(FEATURE_NAMES)


class _PathEncoder(nn.Module):
    """Summarize one stock at a time with attention over seven-session tokens."""

    groups: Tensor

    def __init__(self, width: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.project = nn.Linear(_PATCH * _FEATURES, width)
        self.summary = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.mask = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.position = nn.Parameter(torch.randn(1, 1 + CONTEXT_DAYS // _PATCH, width) * .02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout, activation='gelu', batch_first=True, norm_first=True,
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(width)
        groups = torch.arange(len(GROUP_SIZES)).repeat_interleave(torch.tensor(GROUP_SIZES))
        self.register_buffer('groups', groups, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        n = len(x)
        if self.training:
            # One draw per feature group and stock, held fixed across the window.
            drop = torch.rand(n, len(GROUP_SIZES), device=x.device) < .25
            x = x.masked_fill(drop[:, None, self.groups], 0.)
        tokens = self.project(x.reshape(n, -1, _PATCH * _FEATURES))
        if self.training:
            # One contiguous 21-session block in each 63-session half.
            half = tokens.shape[1] // 2
            start = torch.randint(half - 2, (n, 2, 1), device=x.device)
            offset = torch.arange(half, device=x.device) - start
            masked = ((offset >= 0) & (offset < 3)).reshape(n, -1, 1)
            tokens = torch.where(masked, self.mask, tokens)
        states = torch.cat((self.summary.expand(n, -1, -1), tokens), dim=1)
        states = states + self.position[:, :states.shape[1]]
        for block in self.blocks:
            states = block(states)
        return self.norm(states[:, 0])


class StockJEPAFull(TrainingPhaseMixin, BaseNNModel):
    """Learn latent revisions first, then train the return head on frozen representations.

    Input metadata describes the original daily block. The loader transforms its
    history into 126 daily descriptors and supplies the fitted prior separately.
    Only the representation objective consumes the subsequent 21 observations.
    """

    _default_data_type = NN_DATA_TYPES['stock_jepa_full']
    revision_mean: Tensor
    revision_var: Tensor
    updates: Tensor
    reference: Tensor
    has_reference: Tensor

    def __init__(
        self, input_dim: int = 6, seq_len: int = HISTORY_DAYS, inday_dim: int = 1, num_output: int = 1,
        hidden_dim: int = 128, layers: int = 2, heads: int = 4, dropout: float = .1,
        ema_decay: float = .99, use_revision: bool = True,
    ):
        super().__init__()
        if (input_dim, seq_len, inday_dim, num_output) != (6, HISTORY_DAYS, 1, 1):
            raise ValueError(f'stock_jepa_full requires {HISTORY_DAYS} daily bars and one output')
        if hidden_dim < 2 or heads < 1 or hidden_dim % heads or layers < 1:
            raise ValueError('Expected positive layer and head counts, with heads dividing hidden_dim')
        if not 0. < ema_decay < 1. or not 0. <= dropout < 1.:
            raise ValueError('Expected 0 < ema_decay < 1 and 0 <= dropout < 1')
        self.ema_decay = ema_decay
        self.use_revision = use_revision
        self.encoder = _PathEncoder(hidden_dim, layers, heads, dropout)
        self.mapper = nn.Sequential(
            nn.Linear(PRIOR_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.teacher = deepcopy(self.encoder)
        self.ema_mapper = deepcopy(self.mapper)
        width = 2 * hidden_dim
        self.revision = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, hidden_dim),
        )
        self.register_buffer('revision_mean', torch.zeros(hidden_dim))
        self.register_buffer('revision_var', torch.ones(hidden_dim))
        self.register_buffer('updates', torch.zeros(()))
        self.register_buffer('reference', torch.zeros(SNAPSHOT_SIZE))
        self.register_buffer('has_reference', torch.tensor(False))
        self._pending: tuple[Tensor, Tensor, Tensor] | None = None
        features = _FEATURES + PRIOR_DIM + width
        self.readout = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, width), nn.GELU(), nn.Dropout(.05), nn.Linear(width, 1),
        )
        self.train_only(self.readout)

    def phase_specs(self) -> dict[str, PhaseSpec]:
        return {
            'representation': PhaseSpec('valid.loss_jepa', 'min', can_finish=False),
            'readout': PhaseSpec('valid.rankic', 'max', requires_previous=True),
        }

    def set_phase(self, name: str) -> None:
        if name == 'representation':
            self.train_only(self.encoder, self.mapper, self.revision)
        elif name == 'readout':
            self.train_only(self.readout)
        else:
            raise ValueError(f'Unknown stock_jepa_full phase: {name}')
        self._pending = None
        self.phase = name

    @torch.no_grad()
    def on_optimizer_step(self) -> None:
        """Commit teacher weights and displacement moments after a completed update."""
        if self.phase != 'representation' or self._pending is None:
            return
        for online, target in ((self.encoder, self.teacher), (self.mapper, self.ema_mapper)):
            for src, dst in zip(online.parameters(), target.parameters(), strict=True):
                dst.lerp_(src, 1. - self.ema_decay)
        mean, variance, count = self._pending
        self._pending = None
        # Average the first 100 batches, then use an EMA with decay 0.99.
        weight = (count > 1).float() / (self.updates + 1).clamp_max(100)
        self.revision_mean.lerp_(mean, weight)
        self.revision_var.lerp_(variance, weight)
        self.updates.add_(count > 1)

    def _representation_loss(
        self, context: Tensor, prior: Tensor, anchor: Tensor, revision: Tensor, scale: Tensor,
        future: Tensor, valid: Tensor,
    ) -> Tensor:
        if future.shape != (len(context), FUTURE_DAYS, _FEATURES) or valid.shape != (len(context),):
            raise ValueError('Expected a 21-day target and one validity flag per stock')
        if valid.dtype != torch.bool:
            raise ValueError('jepa_valid must be boolean')
        weight = valid[:, None].float()
        count = weight.sum()
        denom = count.clamp_min(1)
        with torch.no_grad():
            target = self.teacher(future.masked_fill(~valid[:, None, None], 0.)).float()
            delta = target - anchor.float()
            if self.training:
                mean = (delta * weight).sum(0) / denom
                variance = ((delta - mean).square() * weight).sum(0) / denom
                self._pending = mean, variance, count
            normalized = ((delta - self.revision_mean) / scale).clamp(-8., 8.)

        anchor_error = (self.mapper(prior).float() - target).square()
        revision_error = (revision.float() - normalized).square()
        mse = ((anchor_error + revision_error) * weight).mean(-1).sum() / denom
        centered = context.float() - (context.float() * weight).sum(0) / denom
        std = ((centered.square() * weight).sum(0) / denom + 1e-4).sqrt()
        return mse + .1 * F.relu(.5 - std).mean() * (count > 1)

    def forward_tensor(
        self, x: Tensor, *, jepa_prior: Tensor | None = None, jepa_future: Tensor | None = None,
        jepa_valid: Tensor | None = None, jepa_reference: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if x.ndim != 3 or x.shape[1:] != (CONTEXT_DAYS, _FEATURES):
            raise ValueError('Expected one 126-day history of 40 descriptors per stock')
        if jepa_prior is None:
            if self.training or not self.has_reference:
                raise ValueError('Raw prediction requires an archived Stock JEPA ridge reference in evaluation mode')
            snapshot = RidgeSnapshot.unpack(self.reference)
            jepa_prior = snapshot.prior(x[:, -1])
            x = snapshot.standardize(x)
        if jepa_prior.shape != (len(x), PRIOR_DIM):
            raise ValueError('Expected one 16-dimensional point-in-time prior per stock')
        prior = jepa_prior.detach()
        anchor = self.ema_mapper(prior)
        context = self.encoder(x)
        revision = self.revision(torch.cat((context, anchor), dim=1))
        scale = (self.revision_var + 1e-4).sqrt()
        # Use the previous optimizer step's moments so current targets cannot
        # influence either the score or the exported hidden representation.
        delta = self.revision_mean + scale * revision.detach()
        if not self.use_revision:
            delta = torch.zeros_like(delta)
        hidden = torch.cat((x.mean(1), prior, anchor, delta), dim=1).detach()
        score = self.readout(hidden)
        outputs = {'hidden': hidden}
        if self.phase == 'representation' and (self.training or jepa_future is not None or jepa_valid is not None):
            if jepa_future is None or jepa_valid is None:
                raise ValueError('Representation fitting and validation require future paths and validity flags')
            outputs['loss_jepa'] = self._representation_loss(
                context, prior, anchor, revision, scale, jepa_future, jepa_valid,
            )
            # Archive the reference fitted up to the validation boundary once.
            # The earlier blocks still use their own out-of-sample priors above.
            if self.training and jepa_reference is not None and not self.has_reference:
                if jepa_reference.shape != self.reference.shape or not jepa_reference.isfinite().all():
                    raise ValueError('Invalid Stock JEPA ridge reference')
                self.reference.copy_(jepa_reference.detach())
                self.has_reference.fill_(True)
            score = score.detach()
        return score, outputs

    def loss(
        self, pred: Tensor, label: Tensor, weight: Tensor | None = None,
        loss_jepa: Tensor | None = None, **kwargs,
    ) -> dict[str, Tensor]:
        """Only the frozen-feature readout is supervised by return labels."""
        if loss_jepa is not None:
            return {'loss_jepa': loss_jepa}
        valid = torch.isfinite(label)
        observed = pred[valid]
        if not observed.numel():
            return {'mse': observed.sum()}
        return {'mse': mse(observed, label[valid], None if weight is None else weight[valid])}
