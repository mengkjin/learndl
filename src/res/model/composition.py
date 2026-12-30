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

__all__ = ['DEFAULT_FACTORIES']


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


def _build_predictor(binder: BaseTrainer | ModelConfig, kwargs: dict):
    from .prediction.module.module_selector import build_predictor
    return build_predictor(binder, kwargs)


def _component(name: str, config: ModelConfig):
    from .training.future_utils import FutureUtils
    return FutureUtils.get_util(name, config)


@cache
def _managed_training_context():
    # The adapter is stateless. Leases, tickets and notification scopes belong to the current task.
    from src.ops.scheduling.training_context import ManagedTrainingContext
    return ManagedTrainingContext()


DEFAULT_FACTORIES = ModelFactories(
    services=_services, experiments=_experiments, non_production_end=_non_production_end,
    managed_training_context=_managed_training_context,
    load_config=_load_config, archive=_archive, restore=_restore, sample_batch=_sample_batch,
    predictor=_predictor, build_predictor=_build_predictor, component=_component,
)
