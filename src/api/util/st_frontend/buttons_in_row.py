"""Compatibility import for :mod:`src.api.interactive.widgets.buttons_in_row`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.widgets.buttons_in_row import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.widgets.buttons_in_row import *  # noqa: F403

_implementation = import_module('src.api.interactive.widgets.buttons_in_row')

sys.modules[__name__] = _implementation
