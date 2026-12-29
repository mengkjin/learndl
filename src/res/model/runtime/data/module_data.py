"""Compatibility alias for src.res.model.data.module_data."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.module_data import (
        ModuleData as ModuleData,
        SHARED_INPUT_KEYS as SHARED_INPUT_KEYS,
        ModuleDataConfig as ModuleDataConfig,
        SecidFilter as SecidFilter,
        DateFilter as DateFilter,
    )

from src.res.model.data import module_data as _implementation

__all__ = ['ModuleData', 'SHARED_INPUT_KEYS', 'ModuleDataConfig', 'SecidFilter', 'DateFilter']

sys.modules[__name__] = _implementation
