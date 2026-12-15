"""Compatibility import for src.ops.paths."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.paths import ROOT as ROOT

__all__ = []

sys.modules[__name__] = import_module('src.ops.paths')
