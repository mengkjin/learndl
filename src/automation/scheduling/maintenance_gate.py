"""Compatibility import for src.ops.scheduling.maintenance_gate."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.scheduling.maintenance_gate import permit as permit

__all__ = []

sys.modules[__name__] = import_module('src.ops.scheduling.maintenance_gate')
