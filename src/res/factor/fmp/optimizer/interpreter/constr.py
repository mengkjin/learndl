"""Compatibility import for src.res.portfolio.optimizer.interpreter.constr."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.optimizer.interpreter import constr as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.optimizer.interpreter.constr import (
        LinearConstraint,
        BoundConstraint,
        TurnConstraint,
        ShortConstraint,
        CovConstraint,
        FloatAny,
        ArrayAny,
        CovModelType,
    )

__all__ = [
    'LinearConstraint',
    'BoundConstraint',
    'TurnConstraint',
    'ShortConstraint',
    'CovConstraint',
    'FloatAny',
    'ArrayAny',
    'CovModelType',
]

sys.modules[__name__] = _implementation
