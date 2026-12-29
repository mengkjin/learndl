"""Typed interfaces for convenience calls that need an application-level factory."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .config.config import ModelConfig
    from .core.batch import BatchInput
    from .core.model_path import ModelPath
    from .prediction.predictor import ArchivedPredictorModel
    from .prediction.predictor_model import PredictorModel
    from .training.base_trainer import BaseTrainer
    from .training.context import TrainingOperations

__all__ = ['ModelFactories', 'factories']


class ModelFactories(NamedTuple):
    """The model package binds these lazy constructors once, before exporting any class."""

    load_config: Callable[[Path], ModelConfig]
    archive: Callable[[ModelPath], None]
    restore: Callable[[type[ModelPath], str], ModelPath | None]
    sample_batch: Callable[[str, int], BatchInput]
    predictor: Callable[[], type[ArchivedPredictorModel]]
    build_predictor: Callable[[BaseTrainer | ModelConfig, dict], PredictorModel]
    component: Callable[[str, ModelConfig], object]
    managed_training_context: Callable[[], TrainingOperations]


factories: ModelFactories
