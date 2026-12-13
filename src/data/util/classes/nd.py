"""Compatibility import for :mod:`src.data.containers.nd`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.data.containers.nd import *  # noqa: F403

_implementation = import_module('src.data.containers.nd')

__all__ = getattr(_implementation, '__all__', [name for name in vars(_implementation) if not name.startswith('_')])
sys.modules[__name__] = _implementation
