"""Active script owner shared by task execution and local notification capture."""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime
from typing import Protocol

__all__ = ['TaskOwner', 'CURRENT_TASK']


class TaskOwner(Protocol):
    """State supplied by a running task, independent of its concrete scheduler."""

    kwargs: dict
    init_time: datetime
    _artifact_delivery: object | None
    _artifact_results: list[dict]
    _model_run_ids: list[str]

    @property
    def task_name(self) -> str: ...
    @property
    def execution_status(self) -> str: ...
    @property
    def source(self) -> str: ...
    @property
    def email(self) -> bool: ...
    def register_artifact(self, spec: object) -> None: ...
    def __getitem__(self, key: str) -> object: ...


CURRENT_TASK: ContextVar[TaskOwner | None] = ContextVar('artifact_task', default=None)
