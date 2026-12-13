"""Compatibility import for :mod:`src.res.model.runtime.model_update`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.model.runtime.model_update import __all__ as __all__

if TYPE_CHECKING:
    from src.res.model.runtime.model_update import *  # noqa: F403

_implementation = import_module('src.res.model.runtime.model_update')

sys.modules[__name__] = _implementation
