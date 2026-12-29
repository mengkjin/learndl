"""Load test callbacks individually when selected."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .basic import (
        BasicTestResult as BasicTestResult,
        basic_group_stats as basic_group_stats,
    )
    from .detail import (
        DetailedAlphaAnalysis as DetailedAlphaAnalysis,
        FactorChoice as FactorChoice,
    )
    from .factor_residual import (
        FactorResidualDiagnostics as FactorResidualDiagnostics,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.basic': ('BasicTestResult', 'basic_group_stats'),
    '.detail': ('DetailedAlphaAnalysis', 'FactorChoice'),
    '.factor_residual': ('FactorResidualDiagnostics',),
})
