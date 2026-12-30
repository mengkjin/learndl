"""Primitive and factor functions, each loaded on demand."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import primas as primas, factor_func as factor_func

__getattr__, __dir__, __all__ = lazy_exports(
    globals(), {}, modules={'primas': '.primas', 'factor_func': '.factor_func'}
)
