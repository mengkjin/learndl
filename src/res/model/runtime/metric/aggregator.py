"""Compatibility alias for src.res.model.evaluation.metric.aggregator."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.aggregator import (
        AggregatorType as AggregatorType,
        AccuracyAggregator as AccuracyAggregator,
        LossAggregator as LossAggregator,
        MetricAggregator as MetricAggregator,
    )

from src.res.model.evaluation.metric import aggregator as _implementation

__all__ = ['AggregatorType', 'AccuracyAggregator', 'LossAggregator', 'MetricAggregator']

sys.modules[__name__] = _implementation
