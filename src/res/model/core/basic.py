"""
Basic functions for the project
"""
from __future__ import annotations
import torch
from pathlib import Path
from typing import Any , TypeAlias , Mapping

from src.proj import PATH , Base
from src.proj.bases import ModuleType
from src.res.model.identity.names import (
    split_digits_suffix, split_st_prefix, split_module_type_prefix, split_full_name,
    model_module_type, check_null_module_type, is_null_module_type, search_existing_models,
)

__all__ = [
    'ModuleType' , 'TensorReturnType' , 'epoch_key' , 'attempt_key' ,
    'parse_model_input' , 'combine_full_name' , 'split_full_name' ,
    'split_digits_suffix' , 'split_st_prefix' , 'split_module_type_prefix' ,
    'model_module_type' , 'check_null_module_type' , 'is_null_module_type' ,
    'search_existing_models'
]

TensorReturnType : TypeAlias = torch.Tensor | Mapping[str, torch.Tensor]

def epoch_key(epoch : int , phase : int = 0) -> str:
    return f'Ph{phase} Ep{epoch}'

def attempt_key(attempt : int , redo : int = 0) -> str:
    return f'Trial{attempt}-{redo}'

def parse_model_input(model_input : Base.strPath | None) -> dict[str,Any]:
    """return full model name and root path of a given model input"""
    if model_input is None or model_input == '' or model_input == Path(''):
        return {
            'full_name' : '' ,
            'st' : '' ,
            'module_type' : '' ,
            'module_name' : '' ,
            'model_clean_name' : '' ,
            'model_name_index' : ''
        }
    elif isinstance(model_input , Path):
        model_input = model_input.resolve()
        assert model_input.is_relative_to(PATH.model), f'model_input {model_input} is not a subdirectory of {PATH.model}'
        if model_input.parent == PATH.model_st:
            return parse_model_input(f'st@{model_input.name}')
        else:
            return parse_model_input(f'{model_input.parent.name}@{model_input.name}')
    elif isinstance(model_input , str):
        if model_input.startswith('models/'):
            model_input = model_input.removeprefix('models/')
        st , module_type , module_name , model_clean_name , index = split_full_name(model_input.replace('/' , '@').replace('\\' , '@'))
        full_name = combine_full_name(st , module_type , module_name , model_clean_name , index)
        return {
            'full_name' : full_name ,
            'st' : st ,
            'module_type' : module_type ,
            'module_name' : module_name ,
            'model_clean_name' : model_clean_name ,
            'model_name_index' : index
        }
    else:
        raise ValueError(f'Invalid model input [{model_input}]')

def combine_full_name(
    st : str , module_type : str , module_name : str , model_clean_name : str ,
    model_name_index : str | int
) -> str:
    """
    combine a full model name into (st , module_type , module_name , model_clean_name , model_name_index)
    """
    if module_type == 'linear':
        if module_name != 'linear' or model_name_index not in ('', 1):
            raise ValueError('Linear models use linear@schedule_name without a directory index')
        name = f'linear@{model_clean_name}'
    elif is_null_module_type(module_type):
        assert module_name == model_clean_name , f'module_name {module_name} and model_clean_name {model_clean_name} are not the same a {module_type} model'
        assert model_name_index == '' or (isinstance(model_name_index , int) and model_name_index == 1), f'model_name_index {model_name_index} is not empty as a {module_type} model'
        name = f'{module_type}@{module_name}'
    else:
        name = f'{module_type}@{module_name}@{model_clean_name}'
    if (isinstance(model_name_index , str) and model_name_index) or (isinstance(model_name_index , int) and model_name_index >= 2):
        name = f'{name}@{model_name_index}'
    if st:
        name = f'{st}@{name}'
    return name.replace('/' , '@').replace('\\' , '@')
