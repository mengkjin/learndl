"""Compatibility import for :mod:`src.data.containers.datacache`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.data.containers.datacache import __all__ as __all__

if TYPE_CHECKING:
    from src.data.containers.datacache import *  # noqa: F403

_implementation = import_module('src.data.containers.datacache')

sys.modules[__name__] = _implementation
