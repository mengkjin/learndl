"""Compatibility alias for src.res.model.training.deferred_saves."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.deferred_saves import (
        DeferredModelSaves as DeferredModelSaves,
        save_report as save_report,
    )

from src.res.model.training import deferred_saves as _implementation

__all__ = ['DeferredModelSaves', 'save_report']

sys.modules[__name__] = _implementation
