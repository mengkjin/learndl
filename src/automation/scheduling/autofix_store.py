"""Compatibility import for src.ops.scheduling.autofix_store."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.scheduling.autofix_store import Store as Store
    from src.ops.scheduling.autofix_store import state_dir as state_dir

__all__ = []

sys.modules[__name__] = import_module('src.ops.scheduling.autofix_store')
