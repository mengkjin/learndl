"""Model-owned training phases, convergence criteria and module freezing."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Self

from torch import nn

__all__ = ['PhaseSpec', 'PhaseContext', 'TrainingPhaseMixin']


@dataclass(frozen=True)
class PhaseSpec:
    """Model defaults for a named phase. A schedule supplies its epoch budget."""

    monitor: str
    mode: Literal['min', 'max'] = 'max'
    min_epochs: int = 1
    patience: int | None = None
    min_delta: float = 0.
    requires_previous: bool = False
    can_finish: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.monitor, str) or not self.monitor.strip() or self.mode not in ('min', 'max'):
            raise ValueError('A phase needs a monitor and a mode of min or max')
        if type(self.min_epochs) is not int or self.min_epochs < 1:
            raise ValueError('Phase min_epochs must be a positive integer')
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError('Phase patience must be a positive integer or None')
        if type(self.min_delta) not in (int, float) or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError('Phase min_delta must be finite and nonnegative')


@dataclass(frozen=True)
class PhaseContext:
    """Read-only snapshots for a model's optional convergence rule."""

    phase: str
    phase_epoch: int
    metrics: Mapping[str, float]
    best_metrics: Mapping[str, float]
    stale_epochs: int
    history: tuple[Mapping[str, float], ...]
    default_ready: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, 'metrics', MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, 'best_metrics', MappingProxyType(dict(self.best_metrics)))
        object.__setattr__(self, 'history', tuple(MappingProxyType(dict(row)) for row in self.history))


class TrainingPhaseMixin(nn.Module):
    """Implement phase_specs and set_phase in a network to opt into staged fitting.

    The controller owns scheduling and checkpoints. Phase selection is transient so
    loading trained weights into a fresh network preserves its normal inference API.
    """

    phase: str | None = None
    _phase_training_modules: tuple[nn.Module, ...] = ()

    def phase_specs(self) -> Mapping[str, PhaseSpec]:
        """Declare supported phase names and their default completion rules."""
        raise NotImplementedError

    def set_phase(self, name: str) -> None:
        """Apply a complete, repeatable training policy for the selected phase."""
        raise NotImplementedError

    def phase_ready(self, context: PhaseContext) -> bool:
        """Optionally refine convergence within the schedule's epoch limits."""
        return context.default_ready

    def train_only(self, *modules: nn.Module) -> None:
        """Train the selected subtrees, dropping stale gradients across the model."""
        children = set(self.modules()) - {self}
        if not modules or any(module not in children for module in modules):
            raise ValueError('train_only requires submodules of the current network')
        active = {param for module in modules for param in module.parameters()}
        if not active:
            raise ValueError('train_only selected no parameters')
        self.zero_grad(set_to_none=True)
        for param in self.parameters():
            param.requires_grad_(param in active)
        self._phase_training_modules = modules
        self.train(self.training)

    def train_all(self) -> None:
        """Unfreeze all parameters while respecting the network's current mode."""
        self.zero_grad(set_to_none=True)
        self.requires_grad_(True)
        self._phase_training_modules = ()
        self.train(self.training)

    def train(self, mode: bool = True) -> Self:
        """Keep frozen BatchNorm and Dropout in evaluation mode after validation."""
        super().train(mode)
        if mode and self._phase_training_modules:
            for module in self.children():
                module.eval()
            for module in self._phase_training_modules:
                module.train()
        return self
