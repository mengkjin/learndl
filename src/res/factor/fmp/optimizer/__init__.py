"""Compatibility imports for portfolio optimization."""
from __future__ import annotations

from ..generator import PortCreator as _PortCreator
from . import optim, solver, interpreter
from .optim import OptimizedPortfolioCreator

__all__ = ['optim', 'solver', 'interpreter', 'OptimizedPortfolioCreator']

_PortCreator.register(OptimizedPortfolioCreator)
