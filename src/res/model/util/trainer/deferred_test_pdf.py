"""Save a resume report while another model evaluates, with batch-owned completion."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from src.proj import Logger
from src.proj.db.io.figure import figs_to_pdf
from src.shared.file_ops import fsync_dir

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ['DeferredTestPDF']


class DeferredTestPDF:
    """The batch holds the model lock until the PDF and its publication are complete."""

    def __init__(self, executor: ThreadPoolExecutor):
        self.executor = executor
        self.future: Future[bool] | None = None
        self.path: Path | None = None
        self.staged: Path | None = None
        self.on_saved: Callable[[], None] | None = None
        self.publish: Callable[[bool], None] | None = None

    def submit(self, figures: Mapping[str, Figure], path: Path) -> None:
        if self.future is not None:
            raise RuntimeError('Only one detailed PDF is expected per resume test')
        staged = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
        self.path, self.staged = path, staged
        self.future = self.executor.submit(figs_to_pdf, dict(figures), staged)

    def finish(self, *, model_succeeded: bool) -> None:
        assert self.future is not None and self.path is not None and self.staged is not None
        installed = False
        try:
            if not self.future.result():
                raise OSError(f'PDF render returned no result for {self.path}')
            if model_succeeded:
                self.staged.replace(self.path)
                fsync_dir(self.path.parent)
                installed = True
                Logger.note(f'Deferred PDF saved to {self.path}', vb_level=1)
                if self.on_saved is not None:
                    self.on_saved()
        finally:
            self.staged.unlink(missing_ok=True)
            if self.publish is not None:
                self.publish(installed)
