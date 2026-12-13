"""Compatibility import for :mod:`src.res.factor.core.classes.risk_model`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.factor.core.classes.risk_model import __all__ as __all__

if TYPE_CHECKING:
    from src.res.factor.core.classes.risk_model import *  # noqa: F403
    from src.res.factor.core.classes.risk_model import Rmodel as Rmodel

_implementation = import_module('src.res.factor.core.classes.risk_model')

sys.modules[__name__] = _implementation
