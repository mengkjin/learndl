"""Compatibility alias for src.ops.maintenance_jobs.sec_minute_downstream."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.ops.maintenance_jobs import sec_minute_downstream as _implementation

if TYPE_CHECKING:
    from src.ops.maintenance_jobs.sec_minute_downstream import (
        RESUME_REVISION as RESUME_REVISION,
        HF_KEYS as HF_KEYS,
        rebuild_minute_consumers as rebuild_minute_consumers,
    )

__all__ = ['RESUME_REVISION', 'HF_KEYS', 'rebuild_minute_consumers']

sys.modules[__name__] = _implementation
