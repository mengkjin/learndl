"""Daily GRU controls for predicting total and industry/size components of five-day returns."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.proj import Const
from src.res.algo.nn.phase import PhaseSpec, TrainingPhaseMixin

from .RNN import mod_gru

from src.res.algo.registry import NN_DATA_TYPES

__all__ = ['AstgnnBase']


def _industry_means(industry: Tensor, values: Tensor) -> Tensor:
    """Equal-weight means per industry; unrepresented industry columns have mean zero."""
    return (industry.T @ values) / industry.sum(dim=0)[:, None].clamp_min(1)


@torch.no_grad()
def _common_target(label: Tensor, industry: Tensor, size: Tensor, component: str = 'both') -> Tensor:
    """Project standardized returns onto the same exposures as the active common head."""
    # With one industry per stock, first remove industry means, then fit one size slope.
    # This also works when industries are absent or size is in the industry span.
    dtype = torch.float32 if label.device.type == 'mps' else torch.float64
    with torch.autocast(device_type=label.device.type, enabled=False):
        industry, size, z = industry.to(dtype), size.to(dtype), label.to(dtype)
        if component == 'size':
            group_return = torch.zeros_like(z)
            within_size = size - size.mean()
        else:
            group_return = industry @ _industry_means(industry, z)
            if component == 'industry':
                return group_return.to(label.dtype)
            within_size = size - industry @ _industry_means(industry, size)
        energy = within_size.square().sum()
        tolerance = size.square().sum() * (torch.finfo(dtype).eps * max(industry.shape)) ** 2
        slope = (within_size * (z - group_return)).sum() / energy.clamp_min(torch.finfo(dtype).tiny)
        projected = group_return + within_size * torch.where(energy > tolerance, slope, 0.)
    return projected.to(label.dtype)


class AstgnnBase(TrainingPhaseMixin):
    """Shared day/style GRU with optional industry and size return supervision.

    All variants receive the same sorted input streams (day, indus, style).
    Industry is a signal-date one-hot vector. It affects the common head only.
    Only the decomposed variant adds the common prediction to the stock score.
    """

    _default_data_type = NN_DATA_TYPES['astgnn_base']

    def __init__(
        self, input_dim: list[int] | tuple[int, ...], hidden_dim: int = 64,
        dropout: float = 0.1, rnn_layers: int = 2, variant: str = 'single',
        common_weight: float = 1., common_component: str = 'both', **kwargs,
    ):
        super().__init__()
        if variant not in ('single', 'auxiliary', 'decomposed'):
            raise ValueError(f'Unknown astgnn_base variant: {variant}')
        if common_component not in ('both', 'industry', 'size') or (
            common_component != 'both' and variant != 'auxiliary'
        ):
            raise ValueError('common_component must be both, or industry/size for the auxiliary variant')
        self.common_component = common_component
        if len(input_dim) != 3 or input_dim[2] != len(Const.Factor.RISK.style):
            raise ValueError('astgnn_base requires day, industry, and the canonical CNE5 style vector')
        if not math.isfinite(common_weight) or common_weight < 0:
            raise ValueError('common_weight must be finite and nonnegative')
        self.variant = variant
        self.common_weight = common_weight
        self.size_index = Const.Factor.RISK.style.index('size')
        self.project = nn.Sequential(nn.Linear(input_dim[0] + input_dim[2], hidden_dim), nn.Tanh())
        self.encoder = mod_gru(hidden_dim, hidden_dim, num_layers=rnn_layers, dropout=dropout)
        self.stock_head = nn.Linear(hidden_dim, 1)
        self.industry_head = self.size_head = None
        if variant != 'single':
            # Keep the next draw for shared encoder dropout paired with the single-head model.
            with torch.random.fork_rng(devices=[]):
                # Draw both in B's order, but register only the heads used by this experiment.
                industry_head = nn.Linear(hidden_dim, 1)
                size_head = nn.Linear(hidden_dim, 1)
                if common_component != 'size':
                    self.industry_head = industry_head
                if common_component != 'industry':
                    self.size_head = size_head

    def phase_specs(self) -> dict[str, PhaseSpec]:
        """Only the two-head variants support component pretraining."""
        if self.variant == 'single':
            return {}
        return {
            'common': PhaseSpec('valid.common_mse', 'min', min_epochs=10, patience=10, can_finish=False),
            'stock': PhaseSpec('valid.stock_mse', 'min', min_epochs=10, patience=15,
                               requires_previous=True, can_finish=False),
            'joint': PhaseSpec('valid.rankic', 'max', min_epochs=20, patience=20),
        }

    def set_phase(self, name: str) -> None:
        """Learn the common representation, fit a stock readout, or fine-tune both."""
        if name not in self.phase_specs():
            raise ValueError(f'Unsupported astgnn_base {self.variant} phase: {name}')
        if name == 'common':
            heads = [head for head in (self.industry_head, self.size_head) if head is not None]
            self.train_only(self.project, self.encoder, *heads)
        elif name == 'stock':
            self.train_only(self.stock_head)
        else:
            self.train_all()
        self.phase = name

    def forward(self, inputs: list[Tensor] | tuple[Tensor, ...]) -> tuple[Tensor, dict[str, Tensor]]:
        day, industry_window, style = inputs
        if day.ndim != 3 or style.shape[:2] != day.shape[:2] or industry_window.shape[:2] != (len(day), 1):
            raise ValueError('astgnn_base expects aligned day/style sequences and one signal-date industry row')
        hidden = self.encoder(self.project(torch.cat([day, style], dim=-1)))[:, -1]
        stock = self.stock_head(hidden)
        outputs = {'hidden': hidden, 'pred_stock': stock}
        if self.variant == 'single':
            return stock, outputs

        industry = industry_window[:, 0]
        size = style[:, -1, self.size_index:self.size_index + 1]
        common = torch.zeros_like(stock)
        if self.industry_head is not None:
            common = industry @ self.industry_head(_industry_means(industry, hidden))
        if self.size_head is not None:
            exposure = size - size.mean() if self.common_component == 'size' else size
            common = common + exposure * self.size_head(hidden.mean(dim=0, keepdim=True))
        outputs.update(pred_common=common, industry=industry, size=size)
        if self.variant == 'decomposed':
            outputs['score_stock'] = stock
            return stock + common, outputs
        return stock, outputs

    def loss(
        self, pred: Tensor, label: Tensor, pred_stock: Tensor, pred_common: Tensor | None = None,
        industry: Tensor | None = None, size: Tensor | None = None, **kwargs,
    ) -> dict[str, Tensor]:
        """Keep z5 targets fixed across phases and weight the common loss only in joint fitting."""
        if label.shape != pred_stock.shape or label.ndim != 2 or label.shape[1] != 1:
            raise ValueError('astgnn_base requires one standardized five-day return per stock')
        if self.variant == 'single' or (self.phase == 'stock' and self.variant == 'auxiliary'):
            return {'stock_mse': F.mse_loss(pred_stock, label)}
        if pred_common is None or industry is None or size is None:
            raise ValueError('Missing common prediction or industry/size exposures')
        common = _common_target(label, industry, size, self.common_component)
        if self.phase == 'common':
            return {'common_mse': F.mse_loss(pred_common, common)}
        stock_target = label - common if self.variant == 'decomposed' else label
        losses = {'stock_mse': F.mse_loss(pred_stock, stock_target)}
        if self.phase != 'stock':
            losses['common_mse'] = self.common_weight * F.mse_loss(pred_common, common)
        return losses
