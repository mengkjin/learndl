"""Compatibility alias for src.res.risk.risk_model, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.risk import risk_model as _implementation

if TYPE_CHECKING:
    from src.res.risk.risk_model import (
        Attribution as Attribution,
        FillNanType as FillNanType,
        PortType as PortType,
        RISK_MODEL as RISK_MODEL,
        RiskAnalytic as RiskAnalytic,
        RiskAnalyticType as RiskAnalyticType,
        RiskModel as RiskModel,
        RiskProfile as RiskProfile,
        Rmodel as Rmodel,
        get_unique_date as get_unique_date,
    )

__all__ = [
    'Attribution', 'FillNanType', 'PortType', 'RISK_MODEL', 'RiskAnalytic', 'RiskAnalyticType',
    'RiskModel', 'RiskProfile', 'Rmodel', 'get_unique_date',
]

sys.modules[__name__] = _implementation
