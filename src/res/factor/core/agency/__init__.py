"""Retain historical factor imports without starting portfolio construction or analysis."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import port_creator as port_creator
    from .port_creator import (
        PortCreateAccuracy as PortCreateAccuracy,
        PortCreateUtility as PortCreateUtility,
        PortCreator as PortCreator,
        PortCreateResult as PortCreateResult,
    )
    from . import portfolio_accountant as portfolio_accountant
    from .portfolio_accountant import (
        PortfolioAccountManager as PortfolioAccountManager,
        PortfolioAccountant as PortfolioAccountant,
        PortfolioAccount as PortfolioAccount,
    )
    from . import portfolio_conditioner as portfolio_conditioner
    from .portfolio_conditioner import (
        BaseConditioner as BaseConditioner,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.port_creator': ('PortCreateAccuracy', 'PortCreateUtility', 'PortCreator', 'PortCreateResult'),
        '.portfolio_accountant': ('PortfolioAccountManager', 'PortfolioAccountant', 'PortfolioAccount'),
        '.portfolio_conditioner': ('BaseConditioner',),
    },
    modules={
        'port_creator': '.port_creator',
        'portfolio_accountant': '.portfolio_accountant',
        'portfolio_conditioner': '.portfolio_conditioner',
    },
)
