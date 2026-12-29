"""Compatibility alias for src.ops.maintenance_jobs.factor_sequence_repair.repair."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.ops.maintenance_jobs.factor_sequence_repair import repair as _implementation

if TYPE_CHECKING:
    from src.ops.maintenance_jobs.factor_sequence_repair.repair import (
        Checkpoint as Checkpoint,
        SOURCE_RULE as SOURCE_RULE,
        dependency_order as dependency_order,
        run_repair as run_repair,
        arguments as arguments,
        repair_source_digest as repair_source_digest,
    )

__all__ = ['Checkpoint', 'SOURCE_RULE', 'dependency_order', 'run_repair', 'arguments', 'repair_source_digest']

sys.modules[__name__] = _implementation
