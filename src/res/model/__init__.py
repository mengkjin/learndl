"""Public model interfaces. Implementation imports stay lazy."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports
from . import bindings as _bindings
from .composition import DEFAULT_FACTORIES as _defaults

_bindings.factories = _defaults

if TYPE_CHECKING:
    from src.res.model.core.basic import (
        epoch_key as epoch_key,
        attempt_key as attempt_key,
        parse_model_input as parse_model_input,
        combine_full_name as combine_full_name,
    )
    from src.proj.bases import ModuleType as ModuleType
    from src.res.model.identity.names import (
        split_full_name as split_full_name,
        split_digits_suffix as split_digits_suffix,
        split_st_prefix as split_st_prefix,
        split_module_type_prefix as split_module_type_prefix,
        model_module_type as model_module_type,
        check_null_module_type as check_null_module_type,
        is_null_module_type as is_null_module_type,
        search_existing_models as search_existing_models,
    )
    from src.res.model.core.batch import (
        TensorReturnType as TensorReturnType,
        BatchInput as BatchInput,
        BatchOutput as BatchOutput,
        BatchData as BatchData,
    )
    from src.res.model.core.model_path import (
        ModelPath as ModelPath,
        PredictorPath as PredictorPath,
        source_models as source_models,
    )
    from src.res.model.core.model_file import (
        ModelDict as ModelDict,
        ModelFile as ModelFile,
    )
    from src.res.model.core.transform import (
        batch_data_flatten_x as batch_data_flatten_x,
        batch_data_to_boost_input as batch_data_to_boost_input,
        batch_loader_concat as batch_loader_concat,
        batch_loader_to_boost_input as batch_loader_to_boost_input,
    )
    from src.res.model.storage.deposition import (
        Deposition as Deposition,
    )
    from src.res.model.storage.torch_file import (
        TorchFileStorage as TorchFileStorage,
        StoredTorchFileLoader as StoredTorchFileLoader,
    )
    from src.res.model.storage.checkpoint import (
        Checkpoint as Checkpoint,
        CkptEpochRecord as CkptEpochRecord,
    )
    from src.res.model.storage.container import (
        TypedContainer as TypedContainer,
    )
    from src.res.model.config.config import (
        ModelConfig as ModelConfig,
    )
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
    from src.res.model.execution.pipeline import (
        BasePipeline as BasePipeline,
        TrainerPipeline as TrainerPipeline,
    )
    from src.res.model.execution.optimizer import (
        Optimizer as Optimizer,
    )
    from src.res.model.training.status import (
        EpochEvent as EpochEvent,
        EpochRecord as EpochRecord,
        FittingEpochs as FittingEpochs,
        TrainerStatus as TrainerStatus,
    )
    from src.res.model.training.base_trainer import (
        BaseTrainer as BaseTrainer,
    )
    from src.res.model.training.base_callback import (
        BaseCallBack as BaseCallBack,
    )
    from src.res.model.training.pred_recorder import (
        PredRecorder as PredRecorder,
    )
    from src.res.model.prediction.predictor_model import (
        PredictorModel as PredictorModel,
    )
    from src.res.model.training.texts import (
        TrainerTexts as TrainerTexts,
    )
    from src.res.model.data.data_module import (
        DataModule as DataModule,
    )
    from src.res.model.data.dynamic_buffer import (
        DynamicDataBuffer as DynamicDataBuffer,
    )
    from src.res.model.data.batch_input_loader import (
        BatchInputLoader as BatchInputLoader,
        DataloaderParam as DataloaderParam,
    )
    from src.res.model.data.application import (
        get_realistic_batch_data as get_realistic_batch_data,
        get_random_batch_data as get_random_batch_data,
    )
    from .callback import (
        ConsolidateCallBack as ConsolidateCallBack,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.core.basic': ('epoch_key', 'attempt_key', 'parse_model_input', 'combine_full_name'),
    'src.proj.bases': ('ModuleType',),
    'src.res.model.identity.names': ('split_full_name', 'split_digits_suffix', 'split_st_prefix', 'split_module_type_prefix', 'model_module_type', 'check_null_module_type', 'is_null_module_type', 'search_existing_models'),
    'src.res.model.core.batch': ('BatchInput', 'BatchOutput', 'BatchData', 'TensorReturnType'),
    'src.res.model.core.model_path': ('ModelPath', 'PredictorPath', 'source_models'),
    'src.res.model.core.model_file': ('ModelDict', 'ModelFile'),
    'src.res.model.core.transform': ('batch_data_flatten_x', 'batch_data_to_boost_input', 'batch_loader_concat', 'batch_loader_to_boost_input'),
    'src.res.model.storage.deposition': ('Deposition',),
    'src.res.model.storage.torch_file': ('TorchFileStorage', 'StoredTorchFileLoader'),
    'src.res.model.storage.checkpoint': ('Checkpoint', 'CkptEpochRecord'),
    'src.res.model.storage.container': ('TypedContainer',),
    'src.res.model.config.config': ('ModelConfig',),
    'src.res.model.evaluation.metric.components': ('MetricComponent', 'LossComponent', 'AccuracyComponent'),
    'src.res.model.evaluation.metric.functions': ('MetricFunction', 'LossFunction', 'AccuracyFunction', 'NonFiniteAccuracyError', 'RankICFunction'),
    'src.res.model.evaluation.metric.metric_result': ('EpochMetricResult',),
    'src.res.model.evaluation.metric.aggregator': ('AggregatorType', 'AccuracyAggregator', 'LossAggregator', 'MetricAggregator'),
    'src.res.model.evaluation.metric.stage_metrics': ('BatchMetrics', 'EpochMetrics', 'AttemptMetrics', 'ModelMetrics'),
    'src.res.model.evaluation.metric.trainer_metrics': ('TrainerMetrics', 'copy_metric_function'),
    'src.res.model.execution.pipeline': ('BasePipeline', 'TrainerPipeline'),
    'src.res.model.execution.optimizer': ('Optimizer',),
    'src.res.model.training.status': ('EpochEvent', 'EpochRecord', 'FittingEpochs', 'TrainerStatus'),
    'src.res.model.training.base_trainer': ('BaseTrainer',),
    'src.res.model.training.base_callback': ('BaseCallBack',),
    'src.res.model.training.pred_recorder': ('PredRecorder',),
    'src.res.model.prediction.predictor_model': ('PredictorModel',),
    'src.res.model.training.texts': ('TrainerTexts',),
    'src.res.model.data.data_module': ('DataModule',),
    'src.res.model.data.dynamic_buffer': ('DynamicDataBuffer',),
    'src.res.model.data.batch_input_loader': ('BatchInputLoader', 'DataloaderParam'),
    'src.res.model.data.application': ('get_realistic_batch_data', 'get_random_batch_data'),
    '.callback': ('ConsolidateCallBack',),
})
