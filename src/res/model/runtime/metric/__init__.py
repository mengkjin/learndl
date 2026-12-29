"""Compatibility exports for src.res.model.runtime.metric."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.components import (
        MetricComponent as MetricComponent,
        LossComponent as LossComponent,
        AccuracyComponent as AccuracyComponent,
    )
    from src.res.model.evaluation.metric.functions import (
        MetricFunction as MetricFunction,
        LossFunction as LossFunction,
        AccuracyFunction as AccuracyFunction,
        NonFiniteAccuracyError as NonFiniteAccuracyError,
        RankICFunction as RankICFunction,
    )
    from src.res.model.evaluation.metric.metric_result import (
        EpochMetricResult as EpochMetricResult,
    )
    from src.res.model.evaluation.metric.aggregator import (
        AggregatorType as AggregatorType,
        AccuracyAggregator as AccuracyAggregator,
        LossAggregator as LossAggregator,
        MetricAggregator as MetricAggregator,
    )
    from src.res.model.evaluation.metric.stage_metrics import (
        BatchMetrics as BatchMetrics,
        EpochMetrics as EpochMetrics,
        AttemptMetrics as AttemptMetrics,
        ModelMetrics as ModelMetrics,
    )
    from src.res.model.evaluation.metric.trainer_metrics import (
        TrainerMetrics as TrainerMetrics,
        copy_metric_function as copy_metric_function,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.evaluation.metric.components': ('MetricComponent', 'LossComponent', 'AccuracyComponent'),
    'src.res.model.evaluation.metric.functions': ('MetricFunction', 'LossFunction', 'AccuracyFunction', 'NonFiniteAccuracyError', 'RankICFunction'),
    'src.res.model.evaluation.metric.metric_result': ('EpochMetricResult',),
    'src.res.model.evaluation.metric.aggregator': ('AggregatorType', 'AccuracyAggregator', 'LossAggregator', 'MetricAggregator'),
    'src.res.model.evaluation.metric.stage_metrics': ('BatchMetrics', 'EpochMetrics', 'AttemptMetrics', 'ModelMetrics'),
    'src.res.model.evaluation.metric.trainer_metrics': ('TrainerMetrics', 'copy_metric_function'),
})
