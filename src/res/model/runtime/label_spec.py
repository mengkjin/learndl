"""Compatibility alias for src.res.model.config.label_spec."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.label_spec import (
        LabelSpec as LabelSpec,
        parse_labels as parse_labels,
    )

from src.res.model.config import label_spec as _implementation

__all__ = ['LabelSpec', 'parse_labels']

sys.modules[__name__] = _implementation
