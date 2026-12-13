"""Compatibility import for :mod:`src.tasks.recorder`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.tasks.recorder import __all__ as __all__

if TYPE_CHECKING:
    from src.tasks.recorder import *  # noqa: F403

_implementation = import_module('src.tasks.recorder')

sys.modules[__name__] = _implementation
