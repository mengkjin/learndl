"""Compatibility alias for src.res.model.core.model_path."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.core.model_path import (
        ModelPath as ModelPath,
        PredictorPath as PredictorPath,
        source_models as source_models,
    )

from src.res.model.core import model_path as _implementation

__all__ = ['ModelPath', 'PredictorPath', 'source_models']

sys.modules[__name__] = _implementation
