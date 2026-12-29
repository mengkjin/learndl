"""Compatibility alias for src.res.model.storage.container."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.storage.container import (
        TypedContainer as TypedContainer,
    )

from src.res.model.storage import container as _implementation

__all__ = ['TypedContainer']

sys.modules[__name__] = _implementation
