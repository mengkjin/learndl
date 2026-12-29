"""Parse model identities into canonical directories without constructing lifecycle services."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Self

from src.proj import PATH, Base
from src.proj.bases import ModuleType
from .basic import parse_model_input
from ..identity.names import is_null_module_type

__all__ = ['ModelDirectory']


class ModelDirectory:
    def __init__(self , model_input : str | Base.strPath | ModelDirectory | None , **kwargs) -> None:
        super().__init__(**kwargs)

        self.parse_input(model_input.base if isinstance(model_input , ModelDirectory) else model_input)

    def __bool__(self):
        return bool(self.full_name)
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(full_name={self.full_name})'
    def __eq__(self , other : ModelDirectory):
        return self.full_name == other.full_name

    def parse_input(self , model_input : Base.strPath | None):
        parsed_model_input = parse_model_input(model_input)
        self.full_name : str = parsed_model_input.pop('full_name')
        self.full_name_kwargs: dict[str, str] = parsed_model_input
        assert self.full_name_kwargs['st'] in ['st' , ''] , f'st {self.full_name_kwargs['st']} is not valid'
        if isinstance(model_input , Path):
            assert model_input == self.base , f'model_input {model_input} is not the same as base {self.base} , should adjust mannually'

    def copy(self) -> Self:
        return deepcopy(self)

    @property
    def is_short_test(self) -> bool:
        return self.full_name_kwargs['st'] == 'st'
    @property
    def is_null_model(self) -> bool:
        return bool(self) and is_null_module_type(self.module_type)
    @property
    def requires_fit(self) -> bool:
        """Execution capability, independent of null-model naming/config semantics."""
        return self.module_type in ('nn', 'boost')
    @property
    def module_type(self) -> ModuleType:
        return ModuleType(self.full_name_kwargs['module_type'])
    @property
    def model_module(self) -> str:
        return self.full_name_kwargs['module_name']
    @property
    def full_module_name(self) -> str:
        return f'{self.module_type}@{self.model_module}' if self else ''
    @property
    def model_clean_name(self) -> str:
        return self.full_name_kwargs['model_clean_name']
    @property
    def model_name(self) -> str:
        return f'{self.model_clean_name}@{self.model_name_index}' if self.model_name_index > 1 else self.model_clean_name
    @property
    def model_name_index(self) -> int:
        index_str = self.full_name_kwargs['model_name_index']
        if index_str:
            index = int(index_str)
            assert index >= 2 , f'model_name_index {index} must be greater than or equal to 2'
        else:
            index = 1
        return index
    @property
    def base(self) -> Path:
        if self.full_name == '':
            return Path('')
        if self.is_short_test:
            return PATH.model_st / self.full_name.removeprefix('st@')
        else:
            match self.module_type:
                case 'nn':
                    return PATH.model_nn / f'{self.model_module}@{self.model_name}'
                case 'boost':
                    return PATH.model_boost / f'{self.model_module}@{self.model_name}'
                case 'linear':
                    return PATH.model_linear / self.model_clean_name
                case 'factor':
                    return PATH.model_factor / self.model_module
                case _:
                    raise ValueError(f'Invalid module type [{self.module_type}]')
