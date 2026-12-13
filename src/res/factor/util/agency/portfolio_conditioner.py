"""Compatibility import for :mod:`src.res.factor.core.agency.portfolio_conditioner`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.factor.core.agency.portfolio_conditioner import *  # noqa: F403

_implementation = import_module('src.res.factor.core.agency.portfolio_conditioner')

__all__ = getattr(_implementation, '__all__', [name for name in vars(_implementation) if not name.startswith('_')])
sys.modules[__name__] = _implementation
