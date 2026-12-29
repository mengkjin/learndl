"""Compatibility alias for src.res.model.config.provenance."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.provenance import (
        ConfigOrigin as ConfigOrigin,
        ConfigTrace as ConfigTrace,
    )

from src.res.model.config import provenance as _implementation

__all__ = ['ConfigOrigin', 'ConfigTrace']

sys.modules[__name__] = _implementation
