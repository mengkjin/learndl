"""Compatibility import for src.ops.nightly_maintenance."""
from __future__ import annotations

from importlib import import_module
import sys

__all__ = []

sys.modules[__name__] = import_module('src.ops.nightly_maintenance')
