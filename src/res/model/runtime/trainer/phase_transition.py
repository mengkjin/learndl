"""Compatibility alias for src.res.model.training.phase_transition."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.phase_transition import (
        PhaseCyclicLR as PhaseCyclicLR,
        preserve_rng as preserve_rng,
        preserve_module_modes as preserve_module_modes,
        auxiliary_batch as auxiliary_batch,
        evaluate_batches as evaluate_batches,
        validate_recalled_model as validate_recalled_model,
        capture_cycle as capture_cycle,
    )

from src.res.model.training import phase_transition as _implementation

__all__ = ['PhaseCyclicLR', 'preserve_rng', 'preserve_module_modes', 'auxiliary_batch', 'evaluate_batches', 'validate_recalled_model', 'capture_cycle']

sys.modules[__name__] = _implementation
