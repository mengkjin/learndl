"""Compatibility import for :mod:`src.api.interactive.ui.api_adapter`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.ui.api_adapter import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.ui.api_adapter import *  # noqa: F403

_implementation = import_module('src.api.interactive.ui.api_adapter')

sys.modules[__name__] = _implementation
