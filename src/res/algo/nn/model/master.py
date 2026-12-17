"""Market-guided stock Transformer for after-close cross-sectional forecasts."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.res.algo.nn.layer.checkpoint import ActivationCheckpointMixin
from src.res.algo.nn.loss.loss import Loss
from src.shared.numeric.metric import mse

from .base import BaseNNModel
from .master_alpha import ALPHA158, ALPHA360, alpha158, alpha360, scale_alpha
from .master_features import DAILY_FEATURES, WARMUP, daily_features

__all__ = ['MASTER']


class MASTER(ActivationCheckpointMixin, BaseNNModel):
    """One shared market gate, intra-stock attention, peer messages and a last-query readout.

    The loader supplies adjusted bars or raw persisted Alpha158 rows, plus one
    market row per signal date. The last token represents that close.
    """

    daily_context = ('market63',)
    activation_checkpoint_regions = ('intra', 'attend', 'spatial_ff')

    @staticmethod
    def history_length(
        tokens: int, weekly_tokens: int, feature_set: str = 'daily', *, persisted: bool = False,
    ) -> int:
        if not 0 <= weekly_tokens < tokens:
            raise ValueError('MASTER requires at least one daily token')
        warmups = {'daily': WARMUP, 'alpha158': 0 if persisted else 60, 'alpha360': 59}
        if feature_set not in warmups:
            raise ValueError(f'Unknown MASTER feature set: {feature_set}')
        return warmups[feature_set] + tokens + 4 * weekly_tokens

    def __init__(
        self, input_dim: list[int] | tuple[int, ...], hidden_dim: int = 64,
        temporal_heads: int = 4, spatial_heads: int = 2, dropout: float = 0.1,
        peer_mode: str = 'latent', slots: int = 32, query_chunk: int = 256,
        market_gate: bool = True, temperature: float = 2., tokens: int = 16,
        weekly_tokens: int = 0, num_output: int = 1, feature_set: str = 'daily',
        top_loss: str | None = None, top_loss_weight: float = 0.1, top_target_ratio: float = 0.05, **kwargs,
    ):
        super().__init__()
        self.persisted = feature_set == 'alpha158' and tuple(input_dim) == (len(ALPHA158), 63)
        if (not self.persisted and tuple(input_dim) != (6, 63)) or num_output != 1:
            raise ValueError('MASTER expects six daily fields or raw Alpha158, market63 and one prediction per stock')
        if peer_mode not in ('latent', 'dense', 'local'):
            raise ValueError(f'Unknown MASTER peer mode: {peer_mode}')
        if (min(temporal_heads, spatial_heads, hidden_dim, slots, query_chunk) < 1
                or hidden_dim % temporal_heads or hidden_dim % spatial_heads):
            raise ValueError('Use positive slots, chunk and heads, with heads dividing hidden_dim')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('MASTER requires a finite positive temperature')
        if top_loss not in (None, 'soft_topk', 'capped_soft_topk'):
            raise ValueError(f'Unknown MASTER top loss: {top_loss}')
        if not math.isfinite(top_loss_weight) or top_loss_weight <= 0 or not 0 < top_target_ratio <= 1:
            raise ValueError('MASTER requires a positive finite top loss weight and target ratio in (0, 1]')
        self.top_loss = Loss.get(top_loss, target_ratio=top_target_ratio) if top_loss is not None else None
        self.top_loss_weight = top_loss_weight
        self.peer_mode = peer_mode
        self.spatial_heads = spatial_heads
        self.query_chunk = query_chunk
        self.temperature = temperature
        self.weekly_tokens = weekly_tokens
        self.feature_set = feature_set
        self.history = self.history_length(tokens, weekly_tokens, feature_set, persisted=self.persisted)
        self.feature_names = {'daily': DAILY_FEATURES, 'alpha158': ALPHA158, 'alpha360': ALPHA360}[feature_set]

        width = len(self.feature_names)
        self.embed = nn.Linear(width, hidden_dim)
        self.position = nn.Parameter(torch.randn(1, tokens, hidden_dim) * 0.02)
        self.intra = nn.TransformerEncoderLayer(
            hidden_dim, temporal_heads, 2 * hidden_dim, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.spatial_ff = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2 * hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * hidden_dim, hidden_dim), nn.Dropout(dropout),
        )
        self.read_norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.head = nn.Linear(hidden_dim, 1)
        # Draw the same initializer in the no-gate control so the following
        # peer projections and anchors start from identical weights.
        gate = nn.Linear(63, width, bias=False)
        self.gate = gate if market_gate else None
        if peer_mode != 'local':
            self.qkv = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 3 * hidden_dim, bias=False))
            self.mix = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout))
        if peer_mode == 'latent':
            self.anchors = nn.Parameter(torch.randn(1, spatial_heads, slots, hidden_dim // spatial_heads))

    def feature_weights(self, market: Tensor) -> Tensor:
        """Mean-one feature weights. Fixed units avoid fitting a scaler on future dates."""
        if market.shape != (1, 1, 63):
            raise ValueError('MASTER expects one shared [1, 1, 63] signal-date market row')
        if self.gate is None:
            return market.new_ones(1, 1, len(self.feature_names))
        # Each index has one return, then five groups of return and amount moments.
        # Returns are percentage points. Map a 20% amount change to one unit.
        index = market.reshape(3, 21)
        moments = index[:, 1:].reshape(3, 5, 4)
        scaled = torch.cat((moments[..., :2], moments[..., 2:] * 5), dim=-1)
        state = torch.cat((index[:, :1], scaled.flatten(1)), dim=1).reshape_as(market)
        logits = self.gate(state.asinh()) / self.temperature
        return logits.softmax(dim=-1) * logits.size(-1)

    @staticmethod
    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return F.scaled_dot_product_attention(q, k, v)

    def peer_message(self, x: Tensor) -> Tensor:
        n, t, d = x.shape
        # [time, heads, stocks, head_dim]. Each time has its own full universe.
        q, k, v = self.qkv(x).view(n, t, 3, self.spatial_heads, -1).permute(2, 1, 3, 0, 4).unbind(0)
        if self.peer_mode == 'latent':
            anchors = self.anchors.expand(t, -1, -1, -1)
            pooled = self.checkpoint_region('attend', anchors, k, v)
            result = self.checkpoint_region('attend', q, anchors, pooled)
        else:
            # Split queries only. Normalization always spans every stock, including
            # when the callback recomputes one chunk at a time during backward.
            result = torch.cat([
                self.checkpoint_region('attend', part, k, v)
                for part in q.split(self.query_chunk, dim=2)
            ], dim=2)
        return self.mix(result.permute(2, 0, 1, 3).reshape(n, t, d))

    def forward_tensor(
        self, x: Tensor, *, market63: Tensor | None = None, **kwargs: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if market63 is None:
            raise ValueError('MASTER requires market63')
        width = len(ALPHA158) if self.persisted else 6
        if x.ndim != 3 or x.shape[1:] != (self.history, width):
            raise ValueError(f'MASTER requires {self.history} unnormalized daily rows of {width} features')
        if self.feature_set == 'daily':
            x = daily_features(x)
        else:
            if self.persisted:
                # The batch integrity check requires finite values even for undefined correlations.
                raw = x.masked_fill(x == torch.finfo(torch.float32).min, torch.nan)
            else:
                raw = alpha158(x) if self.feature_set == 'alpha158' else alpha360(x)
            x = scale_alpha(raw).to(x.dtype)
            del raw
        if self.weekly_tokens:
            cut = 5 * self.weekly_tokens
            weeks = x[:, :cut].unflatten(1, (self.weekly_tokens, 5)).mean(dim=2)
            x = torch.cat((weeks, x[:, cut:]), dim=1)
        x = self.embed(x * self.feature_weights(market63)) + self.position
        x = self.checkpoint_region('intra', x)
        if self.peer_mode != 'local':
            x = x + self.peer_message(x)
        x = self.read_norm(x + self.checkpoint_region('spatial_ff', x))
        query = self.query(x[:, -1:])
        weights = (query @ x.transpose(1, 2) / math.sqrt(x.size(-1))).softmax(dim=-1)
        hidden = (weights @ x).squeeze(1)
        return self.head(hidden), {'hidden': hidden}

    def loss(self, pred: Tensor, label: Tensor, weight: Tensor | None = None, **kwargs) -> dict[str, Tensor]:
        """Stocks with unknown future returns still contribute signal-date context."""
        valid = torch.isfinite(label)
        observed_pred, observed_label = pred[valid], label[valid]
        losses = {'mse': mse(observed_pred, observed_label, None if weight is None else weight[valid])}
        if self.top_loss is not None:
            # Normalize the long-only portfolio over stocks with observed targets.
            top = self.top_loss(observed_pred.float(), observed_label.float(), dim=0)
            assert isinstance(top, Tensor)
            losses[self.top_loss.key] = self.top_loss_weight * top
        return losses
