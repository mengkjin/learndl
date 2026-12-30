"""Bind research operations lazily without loading the scheduler on domain import."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import cache
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from concurrent.futures import Future
    from pathlib import Path

__all__ = ['ResearchServices', 'BundleDelivery', 'services', 'batch_outputs']


class BundleDelivery(Protocol):
    """Deliver a research bundle verified by its producer."""

    def attachments(self) -> list[Path]: ...
    def handoff(self, folder: Path, category: str, status: str) -> list[dict]: ...
    def send(self, recipient: str | None, *, only_failed: bool,
             transport: Callable[[str, str, str | None, list[Path]], bool] | None) -> dict: ...


class ResearchServices(Protocol):
    """The calling process owns GPU checks, task state and delivery policy."""

    def require_training_cuda(self) -> None: ...
    def check_rl_priority(self, save: Callable[[], None] | None = None) -> None: ...
    def read_rl_config(self, path: Path) -> dict: ...
    def rl_bundle(self, metadata: Path, verify: Callable[[Path], tuple[str, list[Path]]]) -> BundleDelivery: ...
    def register_study(self, path: Path, experiment: str, run: str) -> None: ...
    def batch_outputs(self) -> AbstractContextManager[None]: ...
    def saved(self, path: Path, result: bool | Future[bool] = True) -> None: ...


@cache
def services() -> ResearchServices:
    """Cache only the stateless adapter, never a task, receipt or admission decision."""
    from src.ops.research_services import ManagedResearchServices

    return ManagedResearchServices()


@contextmanager
def batch_outputs() -> Iterator[None]:
    """Resolve the active publisher on entry, including when used as a decorator."""
    with services().batch_outputs():
        yield
