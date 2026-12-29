"""Compatibility alias for src.res.model.lifecycle.manager."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.manager import (
        ModelLifecycle as ModelLifecycle,
    )

from src.res.model.lifecycle import manager as _implementation

__all__ = ['ModelLifecycle']

sys.modules[__name__] = _implementation
