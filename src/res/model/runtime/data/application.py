"""Compatibility alias for src.res.model.data.application."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.application import (
        get_realistic_batch_data as get_realistic_batch_data,
        get_random_batch_data as get_random_batch_data,
    )

from src.res.model.data import application as _implementation

__all__ = ['get_realistic_batch_data', 'get_random_batch_data']

sys.modules[__name__] = _implementation
