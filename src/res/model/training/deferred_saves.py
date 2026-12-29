"""Schedule report writes and finalize deferred resume outputs under the model lock."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from src.proj.db.io.async_saver import AsyncSaver
from src.shared.file_ops import fsync_dir

__all__ = ['DeferredModelSaves', 'save_report']


def save_report(path: Path, frames: Mapping, *, prefix: str) -> Future:
    from src.proj import Logger
    from src.shared.model_report import write_report

    if path.suffix == '.xlsx':
        return AsyncSaver.dfs(frames, path, prefix=prefix)

    def save():
        write_report(path, frames)
        Logger.footnote(f'{prefix} saved to {path}', vb_level=2)
    return AsyncSaver.submit(save)


class DeferredModelSaves:
    def __init__(self):
        # Independent queues preserve each model's write order. A dependent
        # read in the next model can run while this model is still saving.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='resume-save')
        self.writes: dict[Future, str] = {}
        self.staged: dict[Path, Path] = {}
        self.after_writes: list[Callable[[], None]] = []
        self.finish_run: Callable[[str, BaseException | None], None] | None = None
        self.publish: Callable[[str], None] | None = None
        self.log_operation: Callable[[], None] | None = None

    @contextmanager
    def scope(self):
        with AsyncSaver.write_scope(self.writes, self.executor):
            yield

    def ready(self):
        return all(future.done() for future in self.writes)

    def stage_file(self, target: Path) -> Path:
        staged = target.with_name(f'.{target.name}.{uuid4().hex}.tmp')
        self.staged[target] = staged
        return staged

    def finish(self, *, model_succeeded: bool):
        try:
            with self.scope():
                AsyncSaver.wait_all(raise_first_error=True, caller_name='resume_testing')
                if not model_succeeded:
                    if self.publish is not None:
                        self.publish('failed')
                    return
                for target, staged in self.staged.items():
                    staged.replace(target)
                    fsync_dir(target.parent)
                for callback in self.after_writes:
                    callback()
                if self.finish_run is not None:
                    self.finish_run('success', None)
                if self.publish is not None:
                    self.publish('success')
                if self.log_operation is not None:
                    self.log_operation()
        except BaseException as error:
            if self.finish_run is not None:
                self.finish_run('failed', error)
            raise
        finally:
            self.executor.shutdown(wait=True)
            for staged in self.staged.values():
                staged.unlink(missing_ok=True)
            self.after_writes.clear()
            self.publish = self.finish_run = self.log_operation = None
