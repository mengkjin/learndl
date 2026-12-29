"""Compatibility import for src.res.portfolio.analytics.accounts."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.analytics import accounts as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.analytics.accounts import (
        PortfolioAccountant,
        PortfolioAccountManager,
        PortfolioAccount,
        AccountInputDataType,
        AccountInputType,
        AccountConfig,
        AccountAnalyticTaskType,
        PortCreatorType,
    )

__all__ = [
    'PortfolioAccountant',
    'PortfolioAccountManager',
    'PortfolioAccount',
    'AccountInputDataType',
    'AccountInputType',
    'AccountConfig',
    'AccountAnalyticTaskType',
    'PortCreatorType',
]

sys.modules[__name__] = _implementation
