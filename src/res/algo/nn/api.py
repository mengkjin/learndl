"""NN architecture registry for the algo module.

``AVAILABLE_NNS`` maps config string keys to model constructors.  Use
``get_nn_module(name)`` to retrieve a constructor and instantiate it.

Read training categories and input order from the registry so that building
an update plan does not import network implementations.
"""
from __future__ import annotations
from importlib import import_module
from typing import TYPE_CHECKING, cast

from src.res.algo.registry import AVAILABLE_NNS, NN_CATEGORIES, NN_DATA_TYPES

if TYPE_CHECKING:
    from torch import nn
    from . import layer as Layer
    from . import model as Model

__all__ = [
    'AVAILABLE_NNS' , 'get_nn_module' , 'get_nn_category' , 'get_nn_datatype' ,
    'Layer' , 'Model']

def __getattr__(name: str):
    if name in ('Layer', 'Model'):
        return import_module(f'{__package__}.{name.lower()}')
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def get_nn_module(module_name: str) -> type[nn.Module]:
    """Return the model constructor for a given registry key.

    Args:
        module_name: Registry key string (e.g. ``'gru'``, ``'patch_tst'``).

    Returns:
        The model class (not an instance).  Call it with the appropriate
        ``(input_dim, hidden_dim, ...)`` arguments to create a model.

    Raises:
        KeyError: If ``module_name`` is not in ``AVAILABLE_NNS``.
    """
    return cast('type[nn.Module]', AVAILABLE_NNS[module_name])


def get_nn_category(module_name: str) -> str | None:
    """Select the TRA, VAE or ordinary training loop without loading a constructor."""
    return NN_CATEGORIES.get(module_name)


def get_nn_datatype(module_name: str) -> str | None:
    """Return the ordered input overrides declared by a registered network."""
    return NN_DATA_TYPES.get(module_name)
