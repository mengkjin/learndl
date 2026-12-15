"""Compatibility import for src.ops.artifact_exchange.research."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.research import model_result_specs as model_result_specs

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.research')
