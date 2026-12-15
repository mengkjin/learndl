"""Compatibility import for src.ops.artifact_exchange.archive_paths."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.archive_paths import remap as remap
    from src.ops.artifact_exchange.archive_paths import update_state as update_state

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.archive_paths')
