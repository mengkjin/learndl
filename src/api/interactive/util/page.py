"""Compatibility import for :mod:`src.api.interactive.ui.page`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.ui.page import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.ui.page import *  # noqa: F403

_implementation = import_module('src.api.interactive.ui.page')

sys.modules[__name__] = _implementation
