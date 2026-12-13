"""Compatibility import for :mod:`src.workflows.update_records`."""
from __future__ import annotations

from importlib import import_module
import sys
from typing import TYPE_CHECKING
from src.workflows.update_records import __all__ as __all__

if TYPE_CHECKING:
    from src.workflows.update_records import *  # noqa: F403

_implementation = import_module('src.workflows.update_records')

sys.modules[__name__] = _implementation
