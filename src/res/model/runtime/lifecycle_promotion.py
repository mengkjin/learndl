"""Compatibility alias for src.res.model.lifecycle.lifecycle_promotion."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.lifecycle_promotion import (
        registration as registration,
        plan as plan,
        execute as execute,
        still_requested as still_requested,
    )

from src.res.model.lifecycle import lifecycle_promotion as _implementation

__all__ = ['registration', 'plan', 'execute', 'still_requested']

sys.modules[__name__] = _implementation
