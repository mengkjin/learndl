"""Factor definitions, calculations, analysis and compatibility exports."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import (
        core as core,
        loader as loader,
        calculator as calculator,
        fmp as fmp,
        analytic as analytic,
        risk as risk,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
    },
    modules={'core': '.core', 'loader': '.loader', 'calculator': '.calculator', 'fmp': '.fmp', 'analytic': '.analytic', 'risk': '.risk'},
)
