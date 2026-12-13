"""Compatibility import for :mod:`src.res.trading.trade_suggestion`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.trading.trade_suggestion import __all__ as __all__

if TYPE_CHECKING:
    from src.res.trading.trade_suggestion import *  # noqa: F403

_implementation = import_module('src.res.trading.trade_suggestion')

sys.modules[__name__] = _implementation
