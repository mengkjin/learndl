"""Compatibility alias for src.res.model.evaluation.metric.stage_metrics."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.stage_metrics import (
        BatchMetrics as BatchMetrics,
        EpochMetrics as EpochMetrics,
        AttemptMetrics as AttemptMetrics,
        ModelMetrics as ModelMetrics,
        MetricStage as MetricStage,
        BatchMetricKey as BatchMetricKey,
        EpochMetricKey as EpochMetricKey,
        AggregatedMetrics as AggregatedMetrics,
    )

from src.res.model.evaluation.metric import stage_metrics as _implementation

__all__ = ['BatchMetrics', 'EpochMetrics', 'AttemptMetrics', 'ModelMetrics', 'MetricStage', 'BatchMetricKey', 'EpochMetricKey', 'AggregatedMetrics']

sys.modules[__name__] = _implementation
