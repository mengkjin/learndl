"""Public boosting APIs with a lightweight constructor catalog."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from src.res.algo.registry import AVAILABLE_BOOSTS

if TYPE_CHECKING:
    from .booster import GeneralBoostModel, OptunaBoostModel
    from .util import BoostInput, BoostOutput

__all__ = ['AVAILABLE_BOOSTS', 'GeneralBoostModel', 'OptunaBoostModel', 'BoostInput', 'BoostOutput']


def __getattr__(name: str):
    if name in __all__:
        return getattr(import_module("src.res.algo.boost"), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
