"""Read configuration mappings and cache parsed defaults on first use."""
from __future__ import annotations

from functools import cache
from pathlib import Path

from src.proj import Base

from .status_logger import rename_status_callback

__all__ = ['default_parameters', 'get_config_dict']


def get_config_dict(input: dict | Path | list[Path] | Base.FlattenDict | None) -> Base.FlattenDict:
    """
    get flattened config dict from input
    keep nested keys if they are in the input or are not all lowercase
    """
    def keep_nested(k: str) -> bool:
        exclude_keys = ('input.sequence.lens' , 'input.sequence.steps' , 'input.factor.types' ,
                        'train.criterion.loss' , 'train.criterion.accuracy' , 'train.criterion.multilosses' ,
                        'train.trainer.optimizer.param' , 'train.phases' ,
                        'train.boost.param' , 'train.boost.weight' , 'train.boost.valid_metric')
        return (k.endswith(exclude_keys) or not k.islower())
    config = input if isinstance(input, Base.FlattenDict) else Base.FlattenDict.from_input(input, keep_nested=keep_nested)
    renamed = rename_status_callback(dict(config))
    return config if renamed == dict(config) else Base.FlattenDict.from_input(renamed, keep_nested=keep_nested)


@cache
def default_parameters(path: Path) -> Base.FlattenDict:
    """Parse each default config when first needed by a model."""
    return get_config_dict(path)
