"""Compatibility alias of src.res.portfolio.benchmark, including its module-level state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio import benchmark as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.benchmark import (
        Benchmark,
    )

__all__ = ['Benchmark']

sys.modules[__name__] = _implementation
