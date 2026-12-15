"""Compatibility import for src.ops.console."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.console import logger as logger

__all__ = []

sys.modules[__name__] = import_module('src.ops.console')
