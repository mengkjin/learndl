"""Explicitly scoped training services for independent research and managed execution."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Literal, NotRequired, TYPE_CHECKING, TypeAlias, TypedDict

from src.res.model.bindings import factories

if TYPE_CHECKING:
    from src.proj.util.script.result import ScriptResult
    from .base_trainer import BaseTrainer
    from .trainer import ModelTrainer

__all__ = ['TrainingContext', 'TrainingOperations', 'CheckpointStage', 'TrainingPause', 'current_context']

CheckpointStage: TypeAlias = Literal['setup', 'data', 'fit']
_active: ContextVar[TrainingContext | None] = ContextVar('training_context', default=None)


class TrainingPause(TypedDict):
    """Fields consumed by the history recorder. Scheduling owns the full continuation ticket."""

    maintenance: dict[str, object]
    node: list[int] | None
    after_stage: NotRequired[CheckpointStage]


class TrainingContext:
    """Opt-in standalone hooks. Model locks, write verification and history still apply."""

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Bind this invocation, including its lifecycle and recorder, then restore the caller."""
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def permit(self) -> AbstractContextManager[object]:
        return nullcontext()

    def previous_run(self) -> str | None:
        return None

    def pause_ticket(self, error: BaseException) -> TrainingPause | None:
        return None

    def configure_resume(self, config_kwargs: dict, model_kwargs: dict) -> None:
        pass

    def scheduler_available(self) -> bool:
        return False

    def admit_fit(self, model_name: str, *, try_cuda: bool) -> AbstractContextManager[object]:
        return nullcontext()

    def checkpointable(self) -> bool:
        return False

    def validate_active_checkpoint(self) -> list[tuple[int, int]]:
        return []

    def validate_remaining_nodes(self, nodes: Sequence[tuple[int, int]], pending: set[tuple[int, int]]) -> None:
        pass

    def checkpoint(self, trainer: BaseTrainer, *, testing: bool = False, after_stage: CheckpointStage | None = None) -> None:
        pass

    def mark_phase(self, phase: str) -> None:
        pass

    def completed_node(self, stage: Literal['fit', 'test'], date: int, number: int) -> None:
        pass

    def model_run(self, trainer: BaseTrainer) -> AbstractContextManager[object]:
        return nullcontext()


class TrainingOperations(TrainingContext, ABC):
    """Batch operations require a managed adapter even inside a standalone research scope."""

    @staticmethod
    @abstractmethod
    def update_models(trainer_type: type[ModelTrainer], force_update: bool = False, *,
                      production_notice: Callable[[str, str], None] | None = None) -> ScriptResult:
        ...

    @staticmethod
    @abstractmethod
    def resume_testing(trainer_type: type[ModelTrainer], models: bool = True, factors: bool = True,
                       force_resume: bool = False, test_plot: bool = True,
                       wait_async_save: bool = True, *, automatic: bool = False) -> None:
        ...


def current_context() -> TrainingContext:
    """Use the managed context for all ordinary calls. Standalone execution requires explicit activation."""
    active = _active.get()
    return factories.managed_training_context() if active is None else active
