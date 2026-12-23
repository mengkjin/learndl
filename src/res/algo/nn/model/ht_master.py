"""Huatai-style attention gates, masked GRU and full-universe stock attention."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.res.algo.nn.layer.checkpoint import ActivationCheckpointMixin
from src.shared.numeric.ht_master import COLUMNS, MISSING, WINDOWS
from .base import BaseNNModel

__all__ = ['HuataiMaster']


class HuataiMaster(ActivationCheckpointMixin, BaseNNModel):
    """One daily cross-section with optional shared market history. Labels never enter forward."""

    daily_context = ('market84',)
    activation_checkpoint_regions = ('temporal', 'attend', 'ff')

    def __init__(self, input_dim: int | list[int] | tuple[int, ...], dataset: str, backbone: str,
                 gate: str, hidden_dim: int = 64, temporal_heads: int = 4, spatial_heads: int = 2,
                 dropout: float = .1, temperature: float = 3., peer_mode: str = 'dense',
                 query_chunk: int = 256, slots: int = 32, num_output: int = 1, **kwargs):
        super().__init__()
        self.tokens = WINDOWS[dataset][0]
        width = len(COLUMNS[dataset])
        self.width = width
        self.pv = dataset.startswith('htpv')
        dims = (input_dim,) if isinstance(input_dim, int) else tuple(input_dim)
        if dims != ((width,) if self.pv else (width, 84)) or num_output != 1:
            raise ValueError(f'Unexpected {dataset} dimensions {dims}')
        if gate not in ('none', 'linear', 'attention') or self.pv and gate != 'none':
            raise ValueError('PV uses no gate. Other inputs support none, linear, attention.')
        if backbone not in ('gru', 'master') or peer_mode not in ('dense', 'latent'):
            raise ValueError('Unknown HTM backbone or attention mode')
        if (min(query_chunk, slots, hidden_dim, temporal_heads, spatial_heads, temperature) <= 0
                or hidden_dim % temporal_heads or hidden_dim % spatial_heads):
            raise ValueError('Invalid HTM shape or temperature')
        self.gate = gate
        self.backbone = backbone
        self.temperature = temperature
        self.heads = temporal_heads
        self.spatial_heads = spatial_heads
        self.chunk = query_chunk
        self.mode = peer_mode
        self.embed = nn.Linear(width, hidden_dim)
        if gate == 'linear':
            self.scales = nn.Linear(84, width)
        if gate == 'attention':
            self.market_qk = nn.Linear(84, hidden_dim * 2)
            self.values = nn.Linear(width, hidden_dim, bias=False)
            self.gate_out = nn.Linear(hidden_dim, width)
        if backbone == 'master':
            self.position = nn.Parameter(torch.randn(1, self.tokens, hidden_dim) * .02)
            self.temporal = nn.TransformerEncoderLayer(
                hidden_dim, temporal_heads, 2 * hidden_dim, dropout=dropout,
                activation='gelu', batch_first=True, norm_first=True)
            self.qkv = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 3 * hidden_dim, bias=False))
            self.mix = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout))
            self.ff = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2 * hidden_dim),
                                    nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * hidden_dim, hidden_dim))
            if self.mode == 'latent':
                self.anchors = nn.Parameter(torch.randn(1, spatial_heads, slots, hidden_dim // spatial_heads))
        else:
            self.activation_checkpoint_regions = ('gru',)
            self.gru = nn.GRU(hidden_dim, hidden_dim, 2, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.head = nn.Linear(hidden_dim, 1)

    def _condition(self, x: Tensor, market: Tensor | None, valid: Tensor) -> Tensor:
        if self.gate == 'none':
            return x
        if market is None or market.shape != (1, self.tokens, 84):
            raise ValueError('Expected one market sequence aligned with the stock sequence')
        market = market.asinh()
        if self.gate == 'linear':
            return x * (self.scales(market) / self.temperature).softmax(-1) * self.width
        # Q/K are shared across stocks. Mask out missing stock sessions before softmax.
        q, k = self.market_qk(market).view(1, self.tokens, 2, self.heads, -1).permute(2,0,3,1,4).unbind()
        v = self.values(x).view(len(x), self.tokens, self.heads, -1).transpose(1, 2)
        mixed = F.scaled_dot_product_attention(q.expand_as(v), k.expand_as(v), v,
                                              attn_mask=valid[:, None, None, :])
        return x * (1 + self.gate_out(mixed.transpose(1, 2).flatten(2)).tanh())

    @staticmethod
    def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    def _peers(self, x: Tensor, valid: Tensor) -> Tensor:
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.spatial_heads, -1).permute(2,1,3,0,4).unbind()
        mask = valid.T[:, None, None, :]
        if self.mode == 'latent':
            anchors = self.anchors.expand(t, -1, -1, -1)
            pooled = self.checkpoint_region('attend', anchors, k, v, mask)
            out = self.checkpoint_region('attend', q, anchors, pooled, None)
        else:
            # Only split queries. Each query still sees the full set of observed keys.
            out = torch.cat([self.checkpoint_region('attend', part, k, v, mask)
                             for part in q.split(self.chunk, dim=2)], dim=2)
        return self.mix(out.permute(2, 0, 1, 3).reshape(n, t, d))

    def forward_tensor(self, x: Tensor, *, market84: Tensor | None = None,
                       **kwargs: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if x.ndim != 3 or x.shape[1:] != (self.tokens, self.width):
            raise ValueError(f'Expected {self.tokens} tokens with {self.width} features')
        observed = torch.isfinite(x) & (x != MISSING)
        valid = observed.any(-1)
        if not valid[:, -1].all():
            raise ValueError('HTM requires an observed signal-day token')
        x = self.embed(self._condition(x.masked_fill(~observed, 0), market84, valid))
        if self.backbone == 'master':
            x = self.checkpoint_region('temporal', x + self.position, src_key_padding_mask=~valid)
            x = x + self._peers(x, valid)
            x = x + self.checkpoint_region('ff', x)
            last = x[:, -1:]
        else:
            # Stable compaction removes padded observations without changing the order
            # of the real bars. Nothing after the last real bar contributes to readout.
            order = (~valid).long().argsort(dim=1, stable=True)
            x, _ = self.checkpoint_region('gru', x.gather(1, order.unsqueeze(-1).expand_as(x)))
            length = valid.sum(1)
            valid = torch.arange(self.tokens, device=x.device)[None] < length[:, None]
            last = x[torch.arange(len(x), device=x.device), length-1][:, None]
        x = self.norm(x)
        scores = self.query(self.norm(last)) @ x.transpose(1, 2) / math.sqrt(x.size(2))
        weights = scores.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        hidden = (weights @ x).squeeze(1)
        return self.head(hidden), {'hidden': hidden}

    def loss(self, pred: Tensor, label: Tensor, **kwargs) -> dict[str, Tensor]:
        observed = torch.isfinite(label)
        pred, label = pred[observed].float(), label[observed].float()
        if pred.numel() < 2:
            return {'neg_ic': pred.sum() * 0.}
        p = F.normalize(pred - pred.mean(), dim=0, eps=1.e-6)
        y = F.normalize(label - label.mean(), dim=0, eps=1.e-6)
        return {'neg_ic': -(p * y).sum()}
