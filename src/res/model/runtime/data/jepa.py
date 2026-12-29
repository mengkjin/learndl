"""Compatibility alias for src.res.model.data.jepa."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.jepa import (
        JEPAPanel as JEPAPanel,
        setup_jepa_loaders as setup_jepa_loaders,
    )

from src.res.model.data import jepa as _implementation

__all__ = ['JEPAPanel', 'setup_jepa_loaders']

sys.modules[__name__] = _implementation
