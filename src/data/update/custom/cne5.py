"""Compatibility alias for src.res.derived.cne5, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import cne5 as _implementation

if TYPE_CHECKING:
    from src.res.derived.cne5 import (
        CNE5Updater as CNE5Updater,
    )

__all__ = ['CNE5Updater']

sys.modules[__name__] = _implementation
