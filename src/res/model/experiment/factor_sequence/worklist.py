"""Compatibility alias for src.res.model.config.factor_sequence.worklist."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.model.config.factor_sequence import worklist as _implementation

if TYPE_CHECKING:
    from src.res.model.config.factor_sequence.worklist import (
        resolve_schedule as resolve_schedule,
        residual_config as residual_config,
    )


__all__ = ['resolve_schedule', 'residual_config']

sys.modules[__name__] = _implementation
