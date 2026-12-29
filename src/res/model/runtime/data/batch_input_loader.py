"""Compatibility alias for src.res.model.data.batch_input_loader."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.batch_input_loader import (
        BatchInputLoader as BatchInputLoader,
        DataloaderParam as DataloaderParam,
    )

from src.res.model.data import batch_input_loader as _implementation

__all__ = ['BatchInputLoader', 'DataloaderParam']

sys.modules[__name__] = _implementation
