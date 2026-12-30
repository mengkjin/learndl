"""Factor definitions, calculations, and analysis."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .alpha_source import AlphaComponent as AlphaComponent
    from . import (
        core as core,
        loader as loader,
        calculator as calculator,
        analytic as analytic,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.alpha_source': ('AlphaComponent',),
    },
    modules={'core': '.core', 'loader': '.loader', 'calculator': '.calculator', 'analytic': '.analytic'},
)
