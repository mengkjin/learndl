"""Compatibility import for :mod:`src.res.factor.core.classes.analysis_inputs`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.factor.core.classes.analysis_inputs import __all__ as __all__

if TYPE_CHECKING:
    from src.res.factor.core.classes.analysis_inputs import *  # noqa: F403

_implementation = import_module('src.res.factor.core.classes.analysis_inputs')

sys.modules[__name__] = _implementation
