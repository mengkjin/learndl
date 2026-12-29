"""Factor data and named portfolio signals."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .classes.alpha_source import AlphaComponent as AlphaComponent
    from .classes.stock_factor import StockFactor as StockFactor

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.classes.alpha_source': ('AlphaComponent',),
    '.classes.stock_factor': ('StockFactor',),
})
