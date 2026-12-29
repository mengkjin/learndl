"""Compatibility alias for src.res.model.config.schedule."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.schedule import (
        ScheduleConfig as ScheduleConfig,
    )

from src.res.model.config import schedule as _implementation

__all__ = ['ScheduleConfig']

sys.modules[__name__] = _implementation
