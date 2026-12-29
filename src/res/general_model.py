"""Compatibility alias for src.res.core.dated, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.core import dated as _implementation

if TYPE_CHECKING:
    from src.res.core.dated import (
        GeneralModel as GeneralModel,
    )

__all__ = ['GeneralModel']

sys.modules[__name__] = _implementation
