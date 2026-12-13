"""Compatibility import for :mod:`src.api.interactive.ui.navigation`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.ui.navigation import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.ui.navigation import *  # noqa: F403

_implementation = import_module('src.api.interactive.ui.navigation')

sys.modules[__name__] = _implementation
