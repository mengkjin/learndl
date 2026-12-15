"""Forward late imports from pre-upgrade workers to src.ops.maintenance_work."""
from __future__ import annotations

from importlib import import_module
import sys

__all__ = []

sys.modules[__name__] = import_module('src.ops.maintenance_work')
