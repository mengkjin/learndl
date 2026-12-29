"""Risk calculation and published model access, independent of factor discovery."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .api import RiskModelUpdater as RiskModelUpdater
    from .cne5 import TuShareCNE5_Calculator as TuShareCNE5_Calculator
    from .risk_model import (
        Attribution as Attribution, RISK_MODEL as RISK_MODEL, RiskAnalytic as RiskAnalytic,
        RiskModel as RiskModel, RiskProfile as RiskProfile, Rmodel as Rmodel,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.api': ('RiskModelUpdater',),
    '.cne5': ('TuShareCNE5_Calculator',),
    '.risk_model': ('Attribution', 'RISK_MODEL', 'RiskAnalytic', 'RiskModel', 'RiskProfile', 'Rmodel'),
})
