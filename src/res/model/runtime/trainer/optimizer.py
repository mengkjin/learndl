"""Compatibility alias for src.res.model.training.optimizer."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.optimizer import (
        Optimizer as Optimizer,
        NAN_GRADS_HALT as NAN_GRADS_HALT,
        NAN_GRADS_IGNORE as NAN_GRADS_IGNORE,
        CosineScheduler as CosineScheduler,
    )

from src.res.model.training import optimizer as _implementation

__all__ = ['Optimizer', 'NAN_GRADS_HALT', 'NAN_GRADS_IGNORE', 'CosineScheduler']

sys.modules[__name__] = _implementation
