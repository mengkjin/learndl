"""Compatibility alias for src.res.model.evaluation.metric.functions."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.functions import (
        MetricFunction as MetricFunction,
        LossFunction as LossFunction,
        AccuracyFunction as AccuracyFunction,
        NonFiniteAccuracyError as NonFiniteAccuracyError,
        RankICFunction as RankICFunction,
    )

from src.res.model.evaluation.metric import functions as _implementation

__all__ = ['MetricFunction', 'LossFunction', 'AccuracyFunction', 'NonFiniteAccuracyError', 'RankICFunction']

sys.modules[__name__] = _implementation
