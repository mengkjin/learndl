"""Predict gated revisions of multi-horizon financial states and rank a daily stock universe."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import Tensor, nn

from src.data.preprocess.jepa_full import CONTEXT_DAYS, FEATURE_NAMES, FUTURE_DAYS, HISTORY_DAYS, PRIOR_DIM
from src.data.preprocess.jepa_ridge import RidgeSnapshot, SNAPSHOT_SIZE
from src.res.algo.nn.layer.checkpoint import ActivationCheckpointMixin
from src.res.algo.nn.loss import Loss
from src.res.algo.nn.phase import PhaseSpec, TrainingPhaseMixin
from src.shared.numeric.metric import mse, spearman

from .base import BaseNNModel

from src.res.algo.registry import NN_DATA_TYPES

__all__ = ['StockJEPAV3']

_HORIZONS = (5, 10, 20)
_DAILY = tuple(FEATURE_NAMES.index(k) for k in (
    'ret_1', 'gap', 'intraday', 'range', 'close_position', 'close_vwap', 'log_turnover', 'excess_1',
))
_FEATURES = len(FEATURE_NAMES)
_LATENT = 8
_STATE = 11 + _LATENT
_WIDTH = len(_HORIZONS) * _STATE


def _states(path: Tensor, valid: Tensor) -> Tensor:
    """Economic coordinates measured from the entry close, without trailing historical statistics."""
    ret, spread, activity = path.unbind(-1)
    level = ret.cumsum(1)
    drawdown = level.cummax(1).values.clamp_min(0) - level
    total = level[:, -1]
    # Midranks preserve ties and exclude incomplete paths from the distribution.
    ordered = total.masked_fill(~valid, torch.inf).sort().values
    left = torch.searchsorted(ordered, total.contiguous())
    right = torch.searchsorted(ordered, total.contiguous(), right=True)
    percentile = (left + right) * .5 / valid.sum().clamp_min(1)
    half = ret.shape[1] // 2
    return torch.stack((
        ret.std(1, correction=0), ret.clamp_max(0).square().mean(1).sqrt(),
        spread.mean(1), activity.mean(1), drawdown.amax(1),
        activity[:, -half:].mean(1) - activity[:, :half].mean(1),
        ret[:, -half:].mean(1) - ret[:, :half].mean(1),
        total, (ret > 0).float().mean(1), ret.amin(1), percentile,
    ), dim=1)


class _History(nn.Module):
    """Use 20 older weekly tokens and 20 recent daily tokens, all ending by the signal close."""

    def __init__(self, width: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.daily = nn.Sequential(nn.Linear(len(_DAILY), 32), nn.GELU(), nn.Linear(32, _LATENT))
        self.recent = nn.Linear(_FEATURES + _LATENT, width)
        self.weekly = nn.Linear(5 * _FEATURES, width)
        self.position = nn.Parameter(torch.randn(1, 40, width) * .02)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.pool = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.LayerNorm(width))

    def forward(self, x: Tensor) -> Tensor:
        weeks = self.weekly(x[:, -120:-20].reshape(len(x), 20, -1))
        recent = x[:, -20:]
        daily = self.recent(torch.cat((recent, self.daily(recent[:, :, _DAILY])), dim=-1))
        tokens = self.blocks(torch.cat((weeks, daily), dim=1) + self.position)
        return self.pool(torch.cat((tokens[:, -1], tokens.mean(1)), dim=1))


class _Peers(nn.Module):
    """Aggregate and redistribute information across a date via a small set of shared slots."""

    def __init__(self, width: int, slots: int):
        super().__init__()
        self.keys = nn.Linear(width, slots, bias=False)
        self.mix = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, x: Tensor) -> Tensor:
        logits = self.keys(x)
        slots = logits.softmax(0).T @ x
        peers = logits.softmax(1) @ slots
        return self.norm(x + self.mix(torch.cat((x, x - peers), dim=1)))


class StockJEPAV3(ActivationCheckpointMixin, TrainingPhaseMixin, BaseNNModel):
    """Compare history, financial priors and state revisions under the same ranking protocol."""

    _default_data_type = NN_DATA_TYPES['stock_jepa_v3']
    activation_checkpoint_regions = ('encode',)
    reference: Tensor
    has_reference: Tensor

    def __init__(
        self, input_dim: int = 6, seq_len: int = HISTORY_DAYS, inday_dim: int = 1, num_output: int = 1,
        variant: str = 'top', hidden_dim: int = 96, heads: int = 4, layers: int = 2,
        slots: int = 32, chunk_size: int = 512, dropout: float = .1, ema_decay: float = .99,
        top_weight: float = .05, bf16: bool = True,
    ):
        super().__init__()
        if (input_dim, seq_len, inday_dim, num_output) != (6, HISTORY_DAYS, 1, 1):
            raise ValueError(f'stock_jepa_v3 requires {HISTORY_DAYS} raw daily rows and one score')
        if variant not in ('history', 'prior', 'revision', 'peers', 'top', 'no_jepa'):
            raise ValueError(f'Unknown Stock JEPA V3 variant {variant}')
        if min(heads, layers, slots, chunk_size, hidden_dim) < 1 or hidden_dim % heads:
            raise ValueError('Expected positive dimensions with heads dividing hidden_dim')
        if not 0 < ema_decay < 1 or not 0 <= dropout < 1 or not math.isfinite(top_weight) or top_weight <= 0:
            raise ValueError('Invalid EMA, dropout or ranking weight')
        self.variant = variant
        self.use_jepa = variant in ('revision', 'peers', 'top')
        self.use_peers = variant in ('peers', 'top', 'no_jepa')
        self.use_top = variant in ('top', 'no_jepa')
        self.use_state = self.use_jepa or variant == 'no_jepa'
        self.chunk_size = chunk_size
        self.bf16 = bf16
        self.ema_decay = ema_decay
        self.top_weight = top_weight
        # Instantiate in the same order for all ablations, including the supervised control.
        self.encoder = _History(hidden_dim, heads, layers, dropout)
        self.teacher = deepcopy(self.encoder.daily)
        self.peers = _Peers(hidden_dim, slots)
        self.mapper = nn.Sequential(nn.Linear(PRIOR_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, _WIDTH))
        self.ema_mapper = deepcopy(self.mapper)
        self.revision = nn.Sequential(
            nn.Linear(hidden_dim + _WIDTH, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2 * _WIDTH),
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim + 2 * _FEATURES + PRIOR_DIM + 2 * _WIDTH),
            nn.Linear(hidden_dim + 2 * _FEATURES + PRIOR_DIM + 2 * _WIDTH, hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
        self.top_losses = nn.ModuleList([Loss.get('capped_soft_topk', target_ratio=p) for p in (.05, .01)])
        self.register_buffer('reference', torch.zeros(SNAPSHOT_SIZE))
        self.register_buffer('has_reference', torch.tensor(False))
        self.train_only(self.readout)

    def phase_specs(self) -> dict[str, PhaseSpec]:
        first = PhaseSpec('valid.loss_jepa', 'min', can_finish=False) if self.use_jepa else PhaseSpec(
            'valid.rankic', can_finish=False)
        return {
            'representation': first,
            'readout': PhaseSpec('valid.rankic', requires_previous=True, can_finish=False),
            'refine': PhaseSpec('valid.rankic', requires_previous=True),
        }

    def set_phase(self, name: str) -> None:
        if name == 'representation':
            modules: list[nn.Module] = [self.encoder]
            if self.use_peers:
                modules.append(self.peers)
            if self.use_state:
                modules.extend((self.mapper, self.revision))
            if not self.use_jepa:
                modules.append(self.readout)
            self.train_only(*modules)
        elif name == 'readout':
            self.train_only(self.readout)
        elif name == 'refine':
            self.train_only(self.readout, self.revision if self.use_state else self.encoder.pool)
        else:
            raise ValueError(f'Unknown stock_jepa_v3 phase {name}')
        self.phase = name

    @torch.no_grad()
    def on_optimizer_step(self) -> None:
        if self.use_jepa and self.phase == 'representation':
            for target, online in ((self.teacher, self.encoder.daily), (self.ema_mapper, self.mapper)):
                for dst, src in zip(target.parameters(), online.parameters(), strict=True):
                    dst.lerp_(src, 1 - self.ema_decay)

    def encode(self, x: Tensor) -> Tensor:
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=x.is_cuda and self.bf16 and torch.cuda.is_bf16_supported()):
            return self.encoder(x).float()

    @torch.no_grad()
    def _targets(self, future: Tensor, path: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        if (future.shape != (len(path), FUTURE_DAYS, _FEATURES) or valid.shape != future.shape[:2]
                or path.shape != (len(future), 20, 3) or valid.dtype != torch.bool):
            raise ValueError('Expected 21 observed flags and 20 daily changes after entry')
        # No rolling features in the teacher. A later gap cannot censor an earlier horizon.
        daily = future[:, 1:, _DAILY]
        observed = valid[:, 1:] & path.isfinite().all(2) & daily.isfinite().all(2)
        latent = self.teacher(daily.masked_fill(~observed[:, :, None], 0.))
        path = path.masked_fill(~observed[:, :, None], 0.)
        targets, masks = [], []
        for days in _HORIZONS:
            mask = valid[:, :1] & observed[:, :days].all(1, keepdim=True)
            count = mask.sum()
            mask = mask & (count > 3)
            state = torch.cat((_states(path[:, :days], mask[:, 0]), latent[:, :days].mean(1)), dim=1)
            centered = (state - (state * mask).sum(0) / count.clamp_min(1)) * mask
            scale = (centered.square().sum(0) / count.clamp_min(1) + 1e-8).sqrt()
            targets.append((centered / scale).clamp(-5, 5))
            masks.append(mask.expand_as(state))
        return torch.cat(targets, dim=1), torch.cat(masks, dim=1)

    def _objective(
        self, prior: Tensor, anchor: Tensor, delta: Tensor, future: Tensor, path: Tensor, valid: Tensor,
    ) -> dict[str, Tensor]:
        target, mask = self._targets(future, path, valid)
        count = mask.sum().clamp_min(1)
        residual = (target - anchor) * mask
        correction = delta * mask
        anchor_loss = ((self.mapper(prior) - target).square() * mask).sum() / count
        revision_loss = (residual - correction).square().sum() / count
        with torch.no_grad():
            baseline = residual.square().reshape(len(mask), -1, _STATE).sum((0, 1))
            corrected = (residual - correction).square().reshape(len(mask), -1, _STATE).sum((0, 1))
            gain = baseline - corrected
            direction = (correction * residual).sum() / (correction.norm() * residual.norm()).clamp_min(1e-8)
            groups = {'revision': slice(None), 'risk': slice(0, 5), 'change': slice(5, 7),
                      'return': slice(7, 8), 'rank': slice(10, 11), 'embedding': slice(11, None)}
            diagnostics = {f'{name}_r2': gain[idx].sum() / baseline[idx].sum().clamp_min(1e-8)
                           for name, idx in groups.items()}
        return {'loss_jepa': anchor_loss + revision_loss, 'revision_cos': direction,
                'coverage': mask.float().mean(), **diagnostics}

    def forward_tensor(
        self, x: Tensor, *, jepa_prior: Tensor | None = None, jepa_reference: Tensor | None = None,
        jepa_future: Tensor | None = None, jepa_valid: Tensor | None = None, jepa_path: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if x.shape != (len(x), CONTEXT_DAYS, _FEATURES) or not len(x):
            raise ValueError('Expected a complete date of 126 x 40 histories')
        if jepa_prior is None:
            if self.training or not self.has_reference:
                raise ValueError('Raw V3 inference requires an archived ridge reference')
            snapshot = RidgeSnapshot.unpack(self.reference)
            jepa_prior = snapshot.prior(x[:, -1])
            x = snapshot.standardize(x)
        if jepa_prior.shape != (len(x), PRIOR_DIM):
            raise ValueError('Expected a 16-dimensional prior per stock')
        if self.training and jepa_reference is not None and not self.has_reference:
            if jepa_reference.shape != self.reference.shape or not jepa_reference.isfinite().all():
                raise ValueError('Invalid V3 ridge reference')
            self.reference.copy_(jepa_reference.detach())
            self.has_reference.fill_(True)

        prior = jepa_prior.detach() if self.variant != 'history' else torch.zeros_like(jepa_prior)
        # Only the per-stock computation is chunked. Peers, centering and ranking use the whole date.
        context = torch.cat([self.checkpoint_region('encode', part) for part in x.split(self.chunk_size)])
        if self.use_peers:
            context = self.peers(context)
        if self.use_state:
            anchor = self.ema_mapper(prior).detach() if self.use_jepa else self.mapper(prior)
            movement, gate = self.revision(torch.cat((context, anchor), dim=1)).chunk(2, dim=1)
            delta = movement * gate.sigmoid()
            delta = delta - delta.mean(0)
        else:
            anchor = delta = x.new_zeros(len(x), _WIDTH)
        hidden = torch.cat((x[:, -1], x[:, -20:].mean(1), context, prior, anchor, delta), dim=1)
        outputs = {'hidden': hidden.detach()}
        pretrain = self.phase == 'representation' and self.use_jepa
        if pretrain and (self.training or jepa_future is not None):
            if jepa_future is None or jepa_path is None or jepa_valid is None:
                raise ValueError('V3 representation training requires a masked future path')
            outputs.update(self._objective(prior, anchor, delta, jepa_future, jepa_path, jepa_valid))
        return self.readout(hidden.detach() if pretrain else hidden), outputs

    def loss(
        self, pred: Tensor, label: Tensor, weight: Tensor | None = None,
        loss_jepa: Tensor | None = None, **kwargs,
    ) -> dict[str, Tensor]:
        if loss_jepa is not None:
            return {'loss_jepa': loss_jepa}
        observed = label.isfinite()
        score, target = pred[observed], label[observed]
        if not target.numel():
            return {'mse': score.sum()}
        losses = {'mse': mse(score, target, None if weight is None else weight[observed])}
        if self.phase == 'refine' and self.use_top:
            for pct, function in zip((5, 1), self.top_losses, strict=True):
                losses[f'top_{pct}pct'] = self.top_weight * function(score, target) / len(self.top_losses)
        return losses

    def accuracy(
        self, pred: Tensor, label: Tensor, **kwargs,
    ) -> dict[str, Tensor]:
        # Diagnostics belong to the representation workbook only. The ranking
        # stages and final candidate selection keep the usual Spearman score.
        if 'revision_r2' in kwargs:
            return {k: v for k, v in kwargs.items() if k.endswith('_r2') or k in ('revision_cos', 'coverage')}
        return {'spearman': spearman(pred, label)}
