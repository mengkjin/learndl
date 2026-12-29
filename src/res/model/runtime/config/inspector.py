"""Compatibility alias for src.res.model.config.inspector."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.inspector import (
        ModelConfigsInspector as ModelConfigsInspector,
    )

from src.res.model.config import inspector as _implementation

__all__ = ['ModelConfigsInspector']

sys.modules[__name__] = _implementation
