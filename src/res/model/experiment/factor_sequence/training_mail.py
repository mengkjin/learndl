"""Capture training output for the per-attempt delivery record."""
from __future__ import annotations

__all__ = [
    'Tee',
    'capture_log',
]
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from pathlib import Path
import sys


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.original.write(text)

    def flush(self):
        self.log.flush()
        self.original.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


@contextmanager
def capture_log(path):
    with Path(path).open('x', buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            yield
