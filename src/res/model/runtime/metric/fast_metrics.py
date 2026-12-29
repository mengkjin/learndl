"""Compatibility alias for src.res.model.evaluation.metric.fast_metrics."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.fast_metrics import (
        ReusingAccuracyFunction as ReusingAccuracyFunction,
        FastBatchMetrics as FastBatchMetrics,
        FastEpochMetrics as FastEpochMetrics,
    )

from src.res.model.evaluation.metric import fast_metrics as _implementation

__all__ = ['ReusingAccuracyFunction', 'FastBatchMetrics', 'FastEpochMetrics']

sys.modules[__name__] = _implementation
