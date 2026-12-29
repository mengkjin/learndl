"""Compatibility alias of src.res.portfolio.portfolio_conditioner, including its module-level state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio import portfolio_conditioner as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.portfolio_conditioner import (
        AccountConditioner,
        BaseConditioner,
        BalanceOptimisticConditioner,
        BalanceNeutralConditioner,
        BalancePessimisticConditioner,
        ConservativeOptimisticConditioner,
        ConservativeNeutralConditioner,
        ConservativePessimisticConditioner,
        RadicalOptimisticConditioner,
        RadicalNeutralConditioner,
        RadicalPessimisticConditioner,
        ProgressiveConditioner,
    )

__all__ = [
    'AccountConditioner',
    'BaseConditioner',
    'BalanceOptimisticConditioner',
    'BalanceNeutralConditioner',
    'BalancePessimisticConditioner',
    'ConservativeOptimisticConditioner',
    'ConservativeNeutralConditioner',
    'ConservativePessimisticConditioner',
    'RadicalOptimisticConditioner',
    'RadicalNeutralConditioner',
    'RadicalPessimisticConditioner',
    'ProgressiveConditioner',
]

sys.modules[__name__] = _implementation
