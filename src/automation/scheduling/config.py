"""Compatibility import for src.ops.scheduling.config."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.scheduling.config import runtime_dir as runtime_dir

__all__ = []

sys.modules[__name__] = import_module('src.ops.scheduling.config')
