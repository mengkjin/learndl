"""Compatibility alias for src.res.model.config.algorithm."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.algorithm import (
        AlgoConfig as AlgoConfig,
    )

from src.res.model.config import algorithm as _implementation

__all__ = ['AlgoConfig']

sys.modules[__name__] = _implementation
