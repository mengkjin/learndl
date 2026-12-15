"""Compatibility access to src.ops.remote_operations."""
from __future__ import annotations

from importlib import import_module

_target = import_module('src.ops.remote_operations')
__all__ = []


def __getattr__(name: str):
    return getattr(_target, name)


def __dir__():
    return dir(_target)
