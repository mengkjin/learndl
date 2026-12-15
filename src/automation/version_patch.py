"""Compatibility import for src.ops.version_patch."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys
from runpy import run_module

if TYPE_CHECKING:
    from src.ops.version_patch import Context as Context
    from src.ops.version_patch import ROOT as ROOT
    from src.ops.version_patch import code_lease as code_lease
    from src.ops.version_patch import ledger_path as ledger_path
    from src.ops.version_patch import load_patch_support as load_patch_support
    from src.ops.version_patch import status as status

__all__ = []

if __name__ == '__main__':
    run_module('src.ops.version_patch', run_name='__main__')
else:
    sys.modules[__name__] = import_module('src.ops.version_patch')
