"""Compatibility import for src.ops.cli_recovery."""
from __future__ import annotations

from importlib import import_module
import sys
from runpy import run_module
from pathlib import Path

__all__ = []

if __name__ == '__main__':
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    run_module('src.ops.cli_recovery', run_name='__main__')
else:
    sys.modules[__name__] = import_module('src.ops.cli_recovery')
