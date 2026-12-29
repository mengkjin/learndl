"""Compatibility alias for src.ops.experiment_instances, sharing module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.ops import experiment_instances as _implementation

if TYPE_CHECKING:
    from src.ops.experiment_instances import (
        KINDS as KINDS,
        argument as argument,
        discover_instances as discover_instances,
    )

__all__ = ['KINDS', 'argument', 'discover_instances']

sys.modules[__name__] = _implementation
