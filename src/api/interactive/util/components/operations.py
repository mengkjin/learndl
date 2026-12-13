"""Compatibility import for :mod:`src.api.interactive.ui.components.operations`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.ui.components.operations import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.ui.components.operations import *  # noqa: F403

_implementation = import_module('src.api.interactive.ui.components.operations')

sys.modules[__name__] = _implementation
