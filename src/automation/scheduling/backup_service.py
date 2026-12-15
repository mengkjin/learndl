"""Forward late imports from pre-upgrade workers to src.ops.scheduling.backup_service."""
from __future__ import annotations

from importlib import import_module
import sys

__all__ = []

sys.modules[__name__] = import_module('src.ops.scheduling.backup_service')
