"""Compatibility import for :mod:`src.res.factor.core.agency.portfolio_accountant`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.factor.core.agency.portfolio_accountant import __all__ as __all__

if TYPE_CHECKING:
    from src.res.factor.core.agency.portfolio_accountant import *  # noqa: F403
    from src.res.factor.core.agency.portfolio_accountant import PortfolioAccount as PortfolioAccount

_implementation = import_module('src.res.factor.core.agency.portfolio_accountant')

sys.modules[__name__] = _implementation
