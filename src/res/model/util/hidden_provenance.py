"""Compatibility import for :mod:`src.res.model.runtime.hidden_provenance`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.res.model.runtime.hidden_provenance import __all__ as __all__

if TYPE_CHECKING:
    from src.res.model.runtime.hidden_provenance import *  # noqa: F403

_implementation = import_module('src.res.model.runtime.hidden_provenance')

sys.modules[__name__] = _implementation
