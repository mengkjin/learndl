"""Notify the production publisher of completed or pending writes without starting research jobs."""
from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path

__all__ = ['output_saved', 'batch_outputs']


def output_saved(path: Path, result: bool | Future[bool] = True, *, resumed: bool = False) -> None:
    """Forward the original result. The publisher owns eligibility, waits and receipts."""
    from src.ops.artifact_exchange.production import saved

    if resumed:
        saved(path, result, resumed=True)
    else:
        saved(path, result)


@contextmanager
def batch_outputs() -> Iterator[None]:
    """Acquire the caller's publication scope at entry, including for decorated methods."""
    from src.ops.artifact_exchange.production import batch_outputs as publish_batch

    with publish_batch():
        yield
