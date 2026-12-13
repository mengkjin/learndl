"""Compatibility import for :mod:`src.res.model.runtime.trainer.future_utils`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.model.runtime.trainer.future_utils import __all__ as __all__

if TYPE_CHECKING:
    from src.res.model.runtime.trainer.future_utils import *  # noqa: F403

_implementation = import_module('src.res.model.runtime.trainer.future_utils')

sys.modules[__name__] = _implementation
