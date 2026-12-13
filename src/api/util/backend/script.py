"""Compatibility import for :mod:`src.tasks.script`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.tasks.script import __all__ as __all__

if TYPE_CHECKING:
    from src.tasks.script import *  # noqa: F403

_implementation = import_module('src.tasks.script')

sys.modules[__name__] = _implementation
