"""Public research APIs, loaded individually on first access."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data import DataAPI
    from .factor import FactorAPI
    from .model import ModelAPI
    from .trading import TradingAPI
    from .remote import RemoteAPI

__all__ = ['DataAPI', 'FactorAPI', 'ModelAPI', 'TradingAPI', 'RemoteAPI']


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = import_module(f'{__name__}.{name.removesuffix("API").lower()}')
    return getattr(module, name)
