"""Configuration, storage, metrics, training, and data interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .core import (
        ModuleType as ModuleType,
        TensorReturnType as TensorReturnType,
        epoch_key as epoch_key,
        attempt_key as attempt_key,
        parse_model_input as parse_model_input,
        combine_full_name as combine_full_name,
        split_full_name as split_full_name,
        split_digits_suffix as split_digits_suffix,
        split_st_prefix as split_st_prefix,
        split_module_type_prefix as split_module_type_prefix,
        model_module_type as model_module_type,
        check_null_module_type as check_null_module_type,
        is_null_module_type as is_null_module_type,
        search_existing_models as search_existing_models,
        BatchInput as BatchInput,
        BatchOutput as BatchOutput,
        BatchData as BatchData,
        ModelPath as ModelPath,
        PredictorPath as PredictorPath,
        source_models as source_models,
        ModelDict as ModelDict,
        ModelFile as ModelFile,
        batch_data_flatten_x as batch_data_flatten_x,
        batch_data_to_boost_input as batch_data_to_boost_input,
        batch_loader_concat as batch_loader_concat,
        batch_loader_to_boost_input as batch_loader_to_boost_input,
    )
    from .storage import (
        Deposition as Deposition,
        TorchFileStorage as TorchFileStorage,
        StoredTorchFileLoader as StoredTorchFileLoader,
        Checkpoint as Checkpoint,
        CkptEpochRecord as CkptEpochRecord,
        TypedContainer as TypedContainer,
    )
    from .config import ModelConfig as ModelConfig
    from .metric import (
        MetricComponent as MetricComponent,
        LossComponent as LossComponent,
        AccuracyComponent as AccuracyComponent,
        MetricFunction as MetricFunction,
        LossFunction as LossFunction,
        AccuracyFunction as AccuracyFunction,
        NonFiniteAccuracyError as NonFiniteAccuracyError,
        RankICFunction as RankICFunction,
        EpochMetricResult as EpochMetricResult,
        AggregatorType as AggregatorType,
        AccuracyAggregator as AccuracyAggregator,
        LossAggregator as LossAggregator,
        MetricAggregator as MetricAggregator,
        BatchMetrics as BatchMetrics,
        EpochMetrics as EpochMetrics,
        AttemptMetrics as AttemptMetrics,
        ModelMetrics as ModelMetrics,
        TrainerMetrics as TrainerMetrics,
        copy_metric_function as copy_metric_function,
    )
    from .trainer import (
        BasePipeline as BasePipeline,
        TrainerPipeline as TrainerPipeline,
        Optimizer as Optimizer,
        EpochEvent as EpochEvent,
        EpochRecord as EpochRecord,
        FittingEpochs as FittingEpochs,
        TrainerStatus as TrainerStatus,
        BaseTrainer as BaseTrainer,
        BaseCallBack as BaseCallBack,
        PredRecorder as PredRecorder,
        PredictorModel as PredictorModel,
        TrainerTexts as TrainerTexts,
    )
    from .data import (
        DataModule as DataModule,
        DynamicDataBuffer as DynamicDataBuffer,
        BatchInputLoader as BatchInputLoader,
        DataloaderParam as DataloaderParam,
        get_realistic_batch_data as get_realistic_batch_data,
        get_random_batch_data as get_random_batch_data,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.core': ('ModuleType', 'TensorReturnType', 'epoch_key', 'attempt_key', 'parse_model_input', 'combine_full_name', 'split_full_name', 'split_digits_suffix', 'split_st_prefix', 'split_module_type_prefix', 'model_module_type', 'check_null_module_type', 'is_null_module_type', 'search_existing_models', 'BatchInput', 'BatchOutput', 'BatchData', 'ModelPath', 'PredictorPath', 'source_models', 'ModelDict', 'ModelFile', 'batch_data_flatten_x', 'batch_data_to_boost_input', 'batch_loader_concat', 'batch_loader_to_boost_input'),
        '.storage': ('Deposition', 'TorchFileStorage', 'StoredTorchFileLoader', 'Checkpoint', 'CkptEpochRecord', 'TypedContainer'),
        '.config': ('ModelConfig',),
        '.metric': ('MetricComponent', 'LossComponent', 'AccuracyComponent', 'MetricFunction', 'LossFunction', 'AccuracyFunction', 'NonFiniteAccuracyError', 'RankICFunction', 'EpochMetricResult', 'AggregatorType', 'AccuracyAggregator', 'LossAggregator', 'MetricAggregator', 'BatchMetrics', 'EpochMetrics', 'AttemptMetrics', 'ModelMetrics', 'TrainerMetrics', 'copy_metric_function'),
        '.trainer': ('BasePipeline', 'TrainerPipeline', 'Optimizer', 'EpochEvent', 'EpochRecord', 'FittingEpochs', 'TrainerStatus', 'BaseTrainer', 'BaseCallBack', 'PredRecorder', 'PredictorModel', 'TrainerTexts'),
        '.data': ('DataModule', 'DynamicDataBuffer', 'BatchInputLoader', 'DataloaderParam', 'get_realistic_batch_data', 'get_random_batch_data'),
    },
)
