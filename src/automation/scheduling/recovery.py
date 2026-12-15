"""Compatibility import for src.ops.scheduling.recovery."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys
from runpy import run_module

if TYPE_CHECKING:
    from src.ops.scheduling.recovery import evidence as evidence

__all__ = []

if __name__ == '__main__':
    run_module('src.ops.scheduling.recovery', run_name='__main__')
else:
    sys.modules[__name__] = import_module('src.ops.scheduling.recovery')
