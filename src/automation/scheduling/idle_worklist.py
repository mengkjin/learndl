"""Compatibility import for src.ops.scheduling.idle_worklist."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys
from runpy import run_module

if TYPE_CHECKING:
    from src.ops.scheduling.idle_worklist import queue_lock as queue_lock

__all__ = []

if __name__ == '__main__':
    run_module('src.ops.scheduling.idle_worklist', run_name='__main__')
else:
    sys.modules[__name__] = import_module('src.ops.scheduling.idle_worklist')
