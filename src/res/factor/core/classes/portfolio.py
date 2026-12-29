"""Compatibility alias of src.res.portfolio.portfolio, including its module-level state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio import portfolio as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.portfolio import (
        Portfolio,
    )

__all__ = ['Portfolio']

sys.modules[__name__] = _implementation
