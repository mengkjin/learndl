"""Compatibility alias for src.res.general_model, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res import general_model as _implementation

if TYPE_CHECKING:
    from src.res.general_model import (
        GeneralModel as GeneralModel,
    )

__all__ = ['GeneralModel']

sys.modules[__name__] = _implementation
