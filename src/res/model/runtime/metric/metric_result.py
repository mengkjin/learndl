"""Compatibility alias for src.res.model.evaluation.metric.metric_result."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.metric_result import (
        EpochMetricResult as EpochMetricResult,
    )

from src.res.model.evaluation.metric import metric_result as _implementation

__all__ = ['EpochMetricResult']

sys.modules[__name__] = _implementation
