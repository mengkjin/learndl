"""Compatibility alias for src.res.model.prediction.swa."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.swa import (
        choose_swa_method as choose_swa_method,
        SWAEnsembler as SWAEnsembler,
        SWAModel as SWAModel,
        EnsembleBestOne as EnsembleBestOne,
        EnsembleLastOne as EnsembleLastOne,
        EnsembleSWABest as EnsembleSWABest,
        EnsembleSWALast as EnsembleSWALast,
        EnsembleSWA as EnsembleSWA,
        SWAEnsemblerType as SWAEnsemblerType,
        update_swa_bn as update_swa_bn,
    )

from src.res.model.prediction import swa as _implementation

__all__ = ['choose_swa_method', 'SWAEnsembler', 'SWAModel', 'EnsembleBestOne', 'EnsembleLastOne', 'EnsembleSWABest', 'EnsembleSWALast', 'EnsembleSWA', 'SWAEnsemblerType', 'update_swa_bn']

sys.modules[__name__] = _implementation
