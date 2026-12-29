"""Compatibility import for src.res.portfolio.construction.prepared_market."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.construction import prepared_market as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.construction.prepared_market import (
        default_contract,
        fingerprints,
        prepare_market,
        PreparedMarket,
    )

__all__ = [
    'default_contract',
    'fingerprints',
    'prepare_market',
    'PreparedMarket',
]

sys.modules[__name__] = _implementation
