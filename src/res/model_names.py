"""Compatibility alias for src.res.model.identity.names, sharing module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.model.identity import names as _implementation

if TYPE_CHECKING:
    from src.res.model.identity.names import (
        split_digits_suffix as split_digits_suffix,
        split_st_prefix as split_st_prefix,
        split_module_type_prefix as split_module_type_prefix,
        split_full_name as split_full_name,
        model_module_type as model_module_type,
        check_null_module_type as check_null_module_type,
        is_null_module_type as is_null_module_type,
        search_existing_models as search_existing_models,
        available_model_directories as available_model_directories,
        schedule_reference as schedule_reference,
    )

__all__ = [
    'split_digits_suffix', 'split_st_prefix', 'split_module_type_prefix', 'split_full_name',
    'model_module_type', 'check_null_module_type', 'is_null_module_type', 'search_existing_models',
    'available_model_directories', 'schedule_reference',
]

sys.modules[__name__] = _implementation
