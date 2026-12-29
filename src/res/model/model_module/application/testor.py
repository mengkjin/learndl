"""Compatibility alias for src.res.model.evaluation.testor."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.testor import (
        ModelTestor as ModelTestor,
    )

from src.res.model.evaluation import testor as _implementation

__all__ = ['ModelTestor']

sys.modules[__name__] = _implementation
