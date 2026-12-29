"""Compatibility alias for src.res.derived.alpha158, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import alpha158 as _implementation

if TYPE_CHECKING:
    from src.res.derived.alpha158 import (
        Alpha158Updater as Alpha158Updater,
    )

__all__ = ['Alpha158Updater']

sys.modules[__name__] = _implementation
