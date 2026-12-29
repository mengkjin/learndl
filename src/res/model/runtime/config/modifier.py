"""Compatibility alias for src.res.model.config.modifier."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.modifier import (
        ModelConfigModifier as ModelConfigModifier,
        ModelConfigsBatchModifier as ModelConfigsBatchModifier,
        DictLoader as DictLoader,
    )

from src.res.model.config import modifier as _implementation

__all__ = ['ModelConfigModifier', 'ModelConfigsBatchModifier', 'DictLoader']

sys.modules[__name__] = _implementation
