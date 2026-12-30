"""Factor data objects."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .classes.stock_factor import StockFactor as StockFactor

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.classes.stock_factor': ('StockFactor',),
})
