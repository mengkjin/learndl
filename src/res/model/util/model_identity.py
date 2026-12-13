"""Compatibility import for :mod:`src.res.model.runtime.model_identity`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.model.runtime.model_identity import __all__ as __all__

if TYPE_CHECKING:
    from src.res.model.runtime.model_identity import *  # noqa: F403

_implementation = import_module('src.res.model.runtime.model_identity')

sys.modules[__name__] = _implementation
