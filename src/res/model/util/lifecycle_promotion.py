"""Compatibility import for :mod:`src.res.model.runtime.lifecycle_promotion`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.model.runtime.lifecycle_promotion import __all__ as __all__

if TYPE_CHECKING:
    from src.res.model.runtime.lifecycle_promotion import *  # noqa: F403

_implementation = import_module('src.res.model.runtime.lifecycle_promotion')

sys.modules[__name__] = _implementation
