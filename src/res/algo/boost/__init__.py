"""Gradient boosting with independently discoverable backend names."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import api as api
    from .booster import GeneralBoostModel, OptunaBoostModel
    from .util import BoostInput, BoostOutput

__all__ = ['api', 'GeneralBoostModel', 'OptunaBoostModel', 'BoostInput', 'BoostOutput']


def __getattr__(name: str):
    if name == 'api':
        return import_module(f'{__name__}.api')
    if name in ('GeneralBoostModel', 'OptunaBoostModel'):
        return getattr(import_module(f'{__name__}.booster'), name)
    if name in ('BoostInput', 'BoostOutput'):
        return getattr(import_module(f'{__name__}.util'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
