"""Compatibility import for :mod:`src.api.interactive.ui.quick_calls.main`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.ui.quick_calls.main import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.ui.quick_calls.main import *  # noqa: F403

_implementation = import_module('src.api.interactive.ui.quick_calls.main')

sys.modules[__name__] = _implementation
