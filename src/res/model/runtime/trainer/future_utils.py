"""Compatibility alias for src.res.model.training.future_utils."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.future_utils import (
        FutureUtils as FutureUtils,
    )

from src.res.model.training import future_utils as _implementation

__all__ = ['FutureUtils']

sys.modules[__name__] = _implementation
