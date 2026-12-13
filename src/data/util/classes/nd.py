"""Compatibility import for :mod:`src.data.containers.nd`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.data.containers.nd import __all__ as __all__

if TYPE_CHECKING:
    from src.data.containers.nd import *  # noqa: F403

_implementation = import_module('src.data.containers.nd')

sys.modules[__name__] = _implementation
