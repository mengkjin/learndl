"""Compatibility import for src.ops.scheduling.install_check."""
from __future__ import annotations

from importlib import import_module
import sys
from runpy import run_module

__all__ = []

if __name__ == '__main__':
    run_module('src.ops.scheduling.install_check', run_name='__main__')
else:
    sys.modules[__name__] = import_module('src.ops.scheduling.install_check')
