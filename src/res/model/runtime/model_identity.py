"""Compatibility alias for src.res.model.identity.model_identity."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.identity.model_identity import (
        build_identity as build_identity,
        preserve_build as preserve_build,
    )

from src.res.model.identity import model_identity as _implementation

__all__ = ['build_identity', 'preserve_build']

sys.modules[__name__] = _implementation
