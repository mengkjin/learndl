"""Compatibility alias for src.res.model.evaluation.metric.trainer_metrics."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.trainer_metrics import (
        TrainerMetrics as TrainerMetrics,
        copy_metric_function as copy_metric_function,
    )

from src.res.model.evaluation.metric import trainer_metrics as _implementation

__all__ = ['TrainerMetrics', 'copy_metric_function']

sys.modules[__name__] = _implementation
