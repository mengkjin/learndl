"""Compatibility import for :mod:`src.data.containers.data_block`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.data.containers.data_block import __all__ as __all__

if TYPE_CHECKING:
    from src.data.containers.data_block import *  # noqa: F403

_implementation = import_module('src.data.containers.data_block')

sys.modules[__name__] = _implementation
