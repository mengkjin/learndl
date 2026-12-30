"""Compose high-level model operations lazily for standalone and managed entry points."""
from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from .bindings import ExperimentServices, ModelFactories, ModelServices

if TYPE_CHECKING:
    from pathlib import Path

    from .config.config import ModelConfig
    from .core.model_path import ModelPath
    from .training.base_trainer import BaseTrainer

__all__ = ['DEFAULT_FACTORIES', 'ModelComponents']


@cache
def _services() -> ModelServices:
    from src.ops.model_services import ManagedModelServices
    return ManagedModelServices()


@cache
def _experiments() -> ExperimentServices:
    from src.ops.model_services import ManagedExperiments
    return ManagedExperiments()


def _non_production_end(config: ModelConfig) -> int | None:
    from .lifecycle.preparation import non_production_end
    return non_production_end(config)


def _load_config(path: Path):
    from .config.config import ModelConfig
    return ModelConfig(path, stage=0, resume=1)


def _archive(model: ModelPath):
    from src.ops.model_management.archive import move_to_archive
    move_to_archive(model)


def _restore(cls: type[ModelPath], name: str):
    from src.ops.model_management.archive import resume_from_archive
    return resume_from_archive(cls, name)


def _sample_batch(data_type: str, label_num: int):
    from .data.application import sample_batch
    return sample_batch(data_type, label_num)


def _predictor():
    from .prediction.predictor import ArchivedPredictorModel
    return ArchivedPredictorModel


class ModelComponents:
    """Construct only the requested component, for a trainer or a standalone configuration."""

    def model(self, binder: BaseTrainer | ModelConfig, kwargs: dict | None = None):
        from .prediction.module.module_selector import build_predictor
        return build_predictor(binder, {} if kwargs is None else kwargs)

    def callback(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.callback import ConsolidateCallBack
        return ConsolidateCallBack.initialize(trainer_or_config)

    def data(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.data.data_module import DataModule
        return DataModule.initialize(trainer_or_config)

    def status(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.training.status import TrainerStatus
        return TrainerStatus.initialize(trainer_or_config)

    def record(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.training.pred_recorder import PredRecorder
        return PredRecorder(trainer_or_config)

    def texts(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.training.texts import TrainerTexts
        return TrainerTexts(trainer_or_config)

    def container(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.storage.container import TypedContainer
        return TypedContainer()

    def metrics(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.evaluation.metric.trainer_metrics import TrainerMetrics
        return TrainerMetrics(trainer_or_config)

    def checkpoint(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.storage.checkpoint import Checkpoint
        return Checkpoint()

    def deposition(self, trainer_or_config: BaseTrainer | ModelConfig):
        from src.res.model.storage.deposition import Deposition
        return Deposition(trainer_or_config)

    def factor(self, name: str):
        from src.res.factor.calculator import StockFactorHierarchy
        return StockFactorHierarchy.get_factor(name)

    def evaluation_callbacks(self, callbacks):
        from .callback.test.basic import BasicTestResult
        from .callback.test.detail import DetailedAlphaAnalysis
        basic = next((cb for cb in callbacks if isinstance(cb, BasicTestResult)), None)
        detail = next((cb for cb in callbacks if isinstance(cb, DetailedAlphaAnalysis)), None)
        return basic, detail


@cache
def _managed_training_context():
    # The adapter is stateless. Leases, tickets and notification scopes belong to the current task.
    from src.ops.scheduling.training_context import ManagedTrainingContext
    return ManagedTrainingContext()


DEFAULT_FACTORIES = ModelFactories(
    services=_services, experiments=_experiments, non_production_end=_non_production_end,
    managed_training_context=_managed_training_context,
    load_config=_load_config, archive=_archive, restore=_restore, sample_batch=_sample_batch,
    predictor=_predictor, components=ModelComponents(),
)
