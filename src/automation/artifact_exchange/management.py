"""Compatibility import for src.ops.artifact_exchange.management."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.management import MIGRATIONS as MIGRATIONS

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.management')
