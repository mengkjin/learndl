"""Resolve the boosting wrapper or study integration when requested."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from src.res.algo.registry import AVAILABLE_BOOSTS

if TYPE_CHECKING:
    from .general import GeneralBoostModel
    from .optuna import OptunaBoostModel

__all__ = ['AVAILABLE_BOOSTS', 'GeneralBoostModel', 'OptunaBoostModel']


def __getattr__(name: str):
    modules = {'GeneralBoostModel': 'general', 'OptunaBoostModel': 'optuna'}
    if name in modules:
        return getattr(import_module(f'{__name__}.{modules[name]}'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
