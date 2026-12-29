"""Compatibility alias for src.res.model.data.factor_sequence_plan."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.factor_sequence_plan import (
        validate_folds as validate_folds,
        select_fold as select_fold,
    )

from src.res.model.data import factor_sequence_plan as _implementation

__all__ = ['validate_folds', 'select_fold']

sys.modules[__name__] = _implementation
