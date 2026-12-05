"""Capture maintenance console output and render portable HTML mail attachments."""
from __future__ import annotations

__all__ = ['NightCapture', 'mirror_console', 'night_log', 'capture_night', 'save_crash_log', 'html_report']

from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import os
from pathlib import Path
import sys
from time import time
from typing import TextIO
from uuid import uuid4

from src.shared.file_ops import atomic_bytes


class _Mirror:
    def __init__(self, target: TextIO, record: Callable[[str], None]):
        self.target = target
        self.record = record

    def __getattr__(self, name):
        return getattr(self.target, name)

    def flush(self):
        self.target.flush()

    def write(self, text: str):
        result = self.target.write(text)
        self.record(text)
        return result


@contextmanager
def mirror_console(record: Callable[[str], None]) -> Iterator[None]:
    with redirect_stdout(_Mirror(sys.stdout, record)), redirect_stderr(_Mirror(sys.stderr, record)):
        yield


def night_log(run: str | None) -> str | None:
    if not run or run == 'manual':
        return None
    return f'nightly-{sha256(run.encode()).hexdigest()}.log'


@dataclass(frozen=True)
class NightCapture:
    segment: str
    seal: Callable[[], None]
    started: float
    source: str


@contextmanager
def capture_night(folder: Path, run: str, *, manual: bool) -> Iterator[NightCapture]:
    segment = night_log(run) or f'nightly-{uuid4().hex}.log'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / segment).open('a', encoding='utf-8', errors='backslashreplace') as stream:
        def record(text: str) -> None:
            stream.write(text)
            stream.flush()

        def seal() -> None:
            stream.flush()
            os.fsync(stream.fileno())

        with mirror_console(record):
            yield NightCapture(segment, seal, time(), 'Manual launch' if manual else 'Nightly schedule')


def save_crash_log(folder: Path, run: str, files: list[Path]) -> str | None:
    parts = []
    for path in files:
        try:
            parts.append(path.read_text(encoding='utf-8', errors='replace'))
        except OSError:
            continue
    if not parts:
        return None
    segment = f'timeout-{sha256(run.encode()).hexdigest()}.log'
    atomic_bytes(folder / 'segments' / segment, '\n'.join(parts).encode('utf-8'))
    return segment


def html_report(folder: Path, attachment: Path, title: str, body: str, segment: str | None) -> None:
    from src.proj.core import str_to_html

    text = ''
    if segment and Path(segment).name == segment:
        try:
            text = (folder / 'segments' / segment).read_text(encoding='utf-8', errors='replace')
        except FileNotFoundError:
            pass
    heading = escape(title)
    summary = escape(body)
    log = str_to_html(text) if text else 'No execution log was recorded for this notification.'
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{heading}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 1.5rem auto; padding: 0 1rem; max-width: 82rem; color: #202932; }}
h1 {{ font-size: 1.45rem; }} h2 {{ font-size: 1.15rem; }}
pre {{ padding: 1rem; background: #f4f6f8; white-space: pre-wrap; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<h1>{heading}</h1>
<pre>{summary}</pre>
<h2>Execution log</h2>
<pre>{log}</pre>
</body>
</html>
"""
    atomic_bytes(attachment, document.encode('utf-8'))
