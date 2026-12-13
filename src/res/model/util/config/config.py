"""Compatibility import for :mod:`src.res.model.runtime.config.config`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.model.runtime.config.config import __all__ as __all__

if TYPE_CHECKING:
    from src.res.model.runtime.config.config import *  # noqa: F403

_implementation = import_module('src.res.model.runtime.config.config')

sys.modules[__name__] = _implementation
