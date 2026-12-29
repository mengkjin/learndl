"""Compatibility alias for src.res.model.training.status."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.training.status import (
        EpochEvent as EpochEvent,
        EpochRecord as EpochRecord,
        FittingEpochs as FittingEpochs,
        TrainerStatus as TrainerStatus,
    )

from src.res.model.training import status as _implementation

__all__ = ['EpochEvent', 'EpochRecord', 'FittingEpochs', 'TrainerStatus']

sys.modules[__name__] = _implementation
