"""Compatibility import for :mod:`src.api.interactive.widgets.widgets`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.api.interactive.widgets.widgets import __all__ as __all__

if TYPE_CHECKING:
    from src.api.interactive.widgets.widgets import *  # noqa: F403
    from src.api.interactive.widgets.widgets import colored_container as colored_container, subheader_expander as subheader_expander

_implementation = import_module('src.api.interactive.widgets.widgets')

sys.modules[__name__] = _implementation
