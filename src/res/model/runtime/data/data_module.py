"""Compatibility alias for src.res.model.data.data_module."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.data_module import (
        DataModule as DataModule,
    )

from src.res.model.data import data_module as _implementation

__all__ = ['DataModule']

sys.modules[__name__] = _implementation
