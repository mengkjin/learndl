"""Compatibility alias of src.res.universe.prepared_universe, including its module-level state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.universe import prepared_universe as _implementation

if TYPE_CHECKING:
    from src.res.universe.prepared_universe import (
        UniverseBuildReport,
        StaleUniverse,
        PreparedUniverse,
    )

__all__ = ['UniverseBuildReport', 'StaleUniverse', 'PreparedUniverse']

sys.modules[__name__] = _implementation
