"""Compatibility import for src.ops.patch_diagnostics."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.patch_diagnostics import check_open_files as check_open_files

__all__ = []

sys.modules[__name__] = import_module('src.ops.patch_diagnostics')
