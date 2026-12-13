"""Neural network algorithms with an independently discoverable registry."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import api as api

__all__ = ['api']


def __getattr__(name: str):
    if name == 'api':
        return import_module(f'{__name__}.api')
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
