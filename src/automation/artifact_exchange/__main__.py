"""Run the deployed artifact_exchange command."""
from __future__ import annotations

from runpy import run_module

__all__ = []

if __name__ == '__main__':
    run_module('src.ops.artifact_exchange', run_name='__main__')
