"""Compatibility alias of src.res.portfolio.port, including its module-level state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio import port as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.port import (
        Port,
        PortSortKey,
    )

__all__ = ['Port', 'PortSortKey']

sys.modules[__name__] = _implementation
