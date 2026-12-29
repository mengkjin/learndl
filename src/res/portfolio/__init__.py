"""Positions, benchmark portfolios, accounts and portfolio conditions."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .port import Port as Port
    from .portfolio import Portfolio as Portfolio
    from .benchmark import Benchmark as Benchmark
    from .portfolio_accountant import (
        AccountConfig as AccountConfig,
        PortfolioAccount as PortfolioAccount,
        PortfolioAccountant as PortfolioAccountant,
    )
    from .portfolio_conditioner import BaseConditioner as BaseConditioner

# A position alone needs neither attribution models nor the accounting stack.
__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.port': ('Port',),
        '.portfolio': ('Portfolio',),
        '.benchmark': ('Benchmark',),
        '.portfolio_accountant': ('AccountConfig', 'PortfolioAccount', 'PortfolioAccountant'),
        '.portfolio_conditioner': ('BaseConditioner',),
    },
)
