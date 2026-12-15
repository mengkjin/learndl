"""Compatibility import for src.ops.scheduling.priority."""
from __future__ import annotations

from importlib import import_module
import sys

__all__ = []

sys.modules[__name__] = import_module('src.ops.scheduling.priority')
