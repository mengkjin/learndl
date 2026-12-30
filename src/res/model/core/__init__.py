"""Model paths, batch types, and core helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .basic import (
        epoch_key as epoch_key,
        attempt_key as attempt_key,
        parse_model_input as parse_model_input,
        combine_full_name as combine_full_name,
    )
    from src.proj.bases import ModuleType as ModuleType
    from src.res.model.identity.names import (
        split_full_name as split_full_name,
        split_digits_suffix as split_digits_suffix,
        split_st_prefix as split_st_prefix,
        split_module_type_prefix as split_module_type_prefix,
        model_module_type as model_module_type,
        check_null_module_type as check_null_module_type,
        is_null_module_type as is_null_module_type,
        search_existing_models as search_existing_models,
    )
    from .batch import (
        TensorReturnType as TensorReturnType,
        BatchInput as BatchInput,
        BatchOutput as BatchOutput,
        BatchData as BatchData,
    )
    from .model_path import (
        ModelPath as ModelPath,
        PredictorPath as PredictorPath,
        source_models as source_models,
    )
    from .model_file import (
        ModelDict as ModelDict,
        ModelFile as ModelFile,
    )
    from .transform import (
        batch_data_flatten_x as batch_data_flatten_x,
        batch_data_to_boost_input as batch_data_to_boost_input,
        batch_loader_concat as batch_loader_concat,
        batch_loader_to_boost_input as batch_loader_to_boost_input,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.basic': ('epoch_key', 'attempt_key', 'parse_model_input', 'combine_full_name'),
        'src.proj.bases': ('ModuleType',),
        'src.res.model.identity.names': ('split_full_name', 'split_digits_suffix', 'split_st_prefix', 'split_module_type_prefix', 'model_module_type', 'check_null_module_type', 'is_null_module_type', 'search_existing_models'),
        '.batch': ('BatchInput', 'BatchOutput', 'BatchData', 'TensorReturnType'),
        '.model_path': ('ModelPath', 'PredictorPath', 'source_models'),
        '.model_file': ('ModelDict', 'ModelFile'),
        '.transform': ('batch_data_flatten_x', 'batch_data_to_boost_input', 'batch_loader_concat', 'batch_loader_to_boost_input'),
    },
)
