"""Compatibility alias for src.res.model.config.factor_sequence.repaired_schedule."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.model.config.factor_sequence import repaired_schedule as _implementation

if TYPE_CHECKING:
    from src.res.model.config.factor_sequence.repaired_schedule import (
        resolve_repaired as resolve_repaired,
        expanded_folds as expanded_folds,
        GRAPH_LR_PROBE_NODES as GRAPH_LR_PROBE_NODES,
    )


__all__ = ['resolve_repaired', 'expanded_folds', 'GRAPH_LR_PROBE_NODES']

sys.modules[__name__] = _implementation
