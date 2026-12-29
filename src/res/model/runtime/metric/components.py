"""Compatibility alias for src.res.model.evaluation.metric.components."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.components import (
        MetricComponent as MetricComponent,
        LossComponent as LossComponent,
        AccuracyComponent as AccuracyComponent,
        align_shape as align_shape,
    )

from src.res.model.evaluation.metric import components as _implementation

__all__ = ['MetricComponent', 'LossComponent', 'AccuracyComponent', 'align_shape']

sys.modules[__name__] = _implementation
