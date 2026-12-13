"""Compatibility import for :mod:`src.api.contract`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.contract import __all__ as __all__

if TYPE_CHECKING:
    from src.api.contract import *  # noqa: F403

_implementation = import_module('src.api.contract')

sys.modules[__name__] = _implementation
