"""Compatibility import for src.ops.artifact_exchange.result_layout."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.result_layout import run as run

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.result_layout')
