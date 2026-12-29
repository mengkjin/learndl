"""Dated research objects independent of portfolio, factor and training services."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .dated import DatedModel as DatedModel, GeneralModel as GeneralModel
    from .alpha import Amodel as Amodel, AlphaModel as AlphaModel

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.dated': ('DatedModel', 'GeneralModel'),
    '.alpha': ('Amodel', 'AlphaModel'),
})
