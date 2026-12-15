"""Factor research, calculation, portfolio, and risk packages."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import (
        core as core,
        util as util,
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
    modules={'core': '.core', 'util': '.util', 'loader': '.loader', 'calculator': '.calculator', 'fmp': '.fmp', 'analytic': '.analytic', 'risk': '.risk'},
)
