"""Compatibility alias for src.res.model.lifecycle.linear_lifecycle."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.linear_lifecycle import (
        prepare_linear_run as prepare_linear_run,
    )

from src.res.model.lifecycle import linear_lifecycle as _implementation

__all__ = ['prepare_linear_run']

sys.modules[__name__] = _implementation
