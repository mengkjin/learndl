"""Compatibility alias for src.res.model.storage.checkpoint."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.storage.checkpoint import (
        Checkpoint as Checkpoint,
        CkptEpochRecord as CkptEpochRecord,
    )

from src.res.model.storage import checkpoint as _implementation

__all__ = ['Checkpoint', 'CkptEpochRecord']

sys.modules[__name__] = _implementation
