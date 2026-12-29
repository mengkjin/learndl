"""Compatibility exports for src.res.model.runtime.data."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.data.data_module import (
        DataModule as DataModule,
    )
    from src.res.model.data.dynamic_buffer import (
        DynamicDataBuffer as DynamicDataBuffer,
    )
    from src.res.model.data.batch_input_loader import (
        BatchInputLoader as BatchInputLoader,
        DataloaderParam as DataloaderParam,
    )
    from src.res.model.data.application import (
        get_realistic_batch_data as get_realistic_batch_data,
        get_random_batch_data as get_random_batch_data,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.data.data_module': ('DataModule',),
    'src.res.model.data.dynamic_buffer': ('DynamicDataBuffer',),
    'src.res.model.data.batch_input_loader': ('BatchInputLoader', 'DataloaderParam'),
    'src.res.model.data.application': ('get_realistic_batch_data', 'get_random_batch_data'),
})
