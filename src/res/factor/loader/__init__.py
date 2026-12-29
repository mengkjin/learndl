"""Expose research loaders without initializing the calculator registry."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import factor as factor, port as port
    from .blocks import FactorCategory1Loader as FactorCategory1Loader, FactorLoader as FactorLoader

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {'.blocks': ('FactorLoader', 'FactorCategory1Loader')},
    modules={'factor': '.factor', 'port': '.port'},
)
