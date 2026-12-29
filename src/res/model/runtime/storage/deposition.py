"""Compatibility alias for src.res.model.storage.deposition."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.storage.deposition import (
        Deposition as Deposition,
        T as T,
    )

from src.res.model.storage import deposition as _implementation

__all__ = ['Deposition', 'T']

sys.modules[__name__] = _implementation
