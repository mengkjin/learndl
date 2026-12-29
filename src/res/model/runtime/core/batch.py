"""Compatibility alias for src.res.model.core.batch."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.core.batch import (
        BatchInput as BatchInput,
        BatchOutput as BatchOutput,
        BatchData as BatchData,
    )

from src.res.model.core import batch as _implementation

__all__ = ['BatchInput', 'BatchOutput', 'BatchData']

sys.modules[__name__] = _implementation
