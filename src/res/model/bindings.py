"""Typed interfaces for convenience calls that need an application-level factory."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol
from functools import wraps
from collections.abc import Callable, Mapping

if TYPE_CHECKING:
    from concurrent.futures import Future
    from contextlib import AbstractContextManager
    from pathlib import Path
    from re import Pattern

    from .config.config import ModelConfig
    from .core.batch import BatchInput
    from .core.model_path import ModelPath
    from .prediction.predictor import ArchivedPredictorModel
    from .prediction.predictor_model import PredictorModel
    from .training.base_trainer import BaseTrainer
    from .training.context import TrainingOperations

__all__ = ['ModelFactories', 'ModelServices', 'ExperimentServices', 'factories']


class ModelServices(Protocol):
    """Mandatory safety and delivery services, independent of the active training scope."""

    def dependency_change(self, *bases: Path) -> AbstractContextManager[None]: ...
    def remote_worklist_active(self) -> bool: ...
    def allows_empty_fit_resume(self) -> bool: ...
    def require_training_cuda(self) -> None: ...
    def final_model_delivery(self) -> AbstractContextManager[None]: ...
    def publish_approved_model(self, base: Path) -> None: ...
    def batch_outputs(self) -> AbstractContextManager[None]: ...
    def saved(self, path: Path, result: bool | Future[bool] = True) -> None: ...


class ExperimentServices(Protocol):
    """Launch and publication decisions supplied by the experiment host."""

    def schedule_script(self) -> Path: ...
    def verification_script(self, root: Path) -> Path: ...
    def verification_pattern(self) -> Pattern[str]: ...
    def publish_suite(self, folder: Path, status: str) -> None: ...
    def publish_comparison(self, output: Path, run_id: str, mode: str) -> None: ...
    def register_comparison(self, directory: Path, members: tuple[str, ...]) -> None: ...
    def inspect_delivery(self, roots: Mapping[str, Path]) -> Mapping[str, object]: ...


class ModelFactories(NamedTuple):
    """The model package binds these lazy constructors once, before exporting any class."""

    services: Callable[[], ModelServices]
    experiments: Callable[[], ExperimentServices]
    non_production_end: Callable[[ModelConfig], int | None]
    load_config: Callable[[Path], ModelConfig]
    archive: Callable[[ModelPath], None]
    restore: Callable[[type[ModelPath], str], ModelPath | None]
    sample_batch: Callable[[str, int], BatchInput]
    predictor: Callable[[], type[ArchivedPredictorModel]]
    build_predictor: Callable[[BaseTrainer | ModelConfig, dict], PredictorModel]
    component: Callable[[str, ModelConfig], object]
    managed_training_context: Callable[[], TrainingOperations]

    def batch_outputs[**P, R](self, function: Callable[P, R]) -> Callable[P, R]:
        """Acquire the delivery scope at call time, never while importing a predictor."""
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            with self.services().batch_outputs():
                return function(*args, **kwargs)

        return wrapped


factories: ModelFactories
