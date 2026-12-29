"""Compatibility alias for src.res.model.config.status_logger."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.status_logger import (
        OLD as OLD,
        NEW as NEW,
        rename_status_callback as rename_status_callback,
    )

from src.res.model.config import status_logger as _implementation

__all__ = ['OLD', 'NEW', 'rename_status_callback']

sys.modules[__name__] = _implementation
