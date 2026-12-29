"""Compatibility alias for src.res.model.data.operations."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.operations import (
        DataOperator as DataOperator,
    )

from src.res.model.data import operations as _implementation

__all__ = ['DataOperator']

sys.modules[__name__] = _implementation
