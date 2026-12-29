"""Compatibility alias for src.res.model.core.basic."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.core.basic import (
        ModuleType as ModuleType,
        TensorReturnType as TensorReturnType,
        epoch_key as epoch_key,
        attempt_key as attempt_key,
        parse_model_input as parse_model_input,
        combine_full_name as combine_full_name,
        split_full_name as split_full_name,
        split_digits_suffix as split_digits_suffix,
        split_st_prefix as split_st_prefix,
        split_module_type_prefix as split_module_type_prefix,
        model_module_type as model_module_type,
        check_null_module_type as check_null_module_type,
        is_null_module_type as is_null_module_type,
        search_existing_models as search_existing_models,
    )

from src.res.model.core import basic as _implementation

__all__ = ['ModuleType', 'TensorReturnType', 'epoch_key', 'attempt_key', 'parse_model_input', 'combine_full_name', 'split_full_name', 'split_digits_suffix', 'split_st_prefix', 'split_module_type_prefix', 'model_module_type', 'check_null_module_type', 'is_null_module_type', 'search_existing_models']

sys.modules[__name__] = _implementation
