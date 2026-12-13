"""Compatibility import for :mod:`src.api.interactive.ui.session_control`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.ui.session_control import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.ui.session_control import *  # noqa: F403

_implementation = import_module('src.api.interactive.ui.session_control')

sys.modules[__name__] = _implementation
