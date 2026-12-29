"""Compatibility alias for src.res.model.core.model_file."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.core.model_file import (
        ModelDict as ModelDict,
        ModelFile as ModelFile,
    )

from src.res.model.core import model_file as _implementation

__all__ = ['ModelDict', 'ModelFile']

sys.modules[__name__] = _implementation
