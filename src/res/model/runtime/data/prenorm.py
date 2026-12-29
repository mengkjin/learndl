"""Compatibility alias for src.res.model.data.prenorm."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.prenorm import (
        PrenormOperator as PrenormOperator,
        SingleDataPrenorm as SingleDataPrenorm,
        SpecialDataPrenorm as SpecialDataPrenorm,
    )

from src.res.model.data import prenorm as _implementation

__all__ = ['PrenormOperator', 'SingleDataPrenorm', 'SpecialDataPrenorm']

sys.modules[__name__] = _implementation
