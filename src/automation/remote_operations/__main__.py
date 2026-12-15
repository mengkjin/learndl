"""Run the deployed remote_operations command."""
from __future__ import annotations

from runpy import run_module

__all__ = []

if __name__ == '__main__':
    run_module('src.ops.remote_operations', run_name='__main__')
