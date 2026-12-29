"""Compatibility alias for src.ops.maintenance_jobs.factor_sequence_repair.recovery."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.ops.maintenance_jobs.factor_sequence_repair import recovery as _implementation

if TYPE_CHECKING:
    from src.ops.maintenance_jobs.factor_sequence_repair.recovery import (
        RecoverySource as RecoverySource,
        run_recovery as run_recovery,
    )

__all__ = ['RecoverySource', 'run_recovery']

sys.modules[__name__] = _implementation
