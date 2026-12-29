"""Compatibility alias for src.res.model.training.base_callback."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.base_callback import (
        BaseCallBack as BaseCallBack,
    )

from src.res.model.training import base_callback as _implementation

__all__ = ['BaseCallBack']

sys.modules[__name__] = _implementation
