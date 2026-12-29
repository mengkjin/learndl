"""Compatibility alias of src.res.universe.universe, including its module-level state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.universe import universe as _implementation

if TYPE_CHECKING:
    from src.res.universe.universe import (
        Universe,
        UniverseExclusions,
    )

__all__ = ['Universe', 'UniverseExclusions']

sys.modules[__name__] = _implementation
