"""Capture maintenance console output and render portable HTML mail attachments."""
from __future__ import annotations

__all__ = ['NightCapture', 'mirror_console', 'night_log', 'capture_night', 'save_crash_log', 'html_report']

from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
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
            from src.proj.util.catcher import HtmlCatcher

            stream.flush()
            os.fsync(stream.fileno())
            catcher = HtmlCatcher.PrimaryInstance
            if catcher is not None and catcher.category == 'nightly_maintenance':
                try:
                    atomic_bytes((folder / segment).with_suffix('.html'), catcher.generate_html().encode('utf-8'))
                except (OSError, ValueError) as exc:
                    from src.proj import Logger

                    Logger.warning(f'Nightly HTML snapshot unavailable: {exc}', vb_level=0)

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
    from src.proj.util.catcher import HtmlCatcher
    from src.proj.util.catcher.basic import TimedOutput

    text = ''
    if segment and Path(segment).name == segment:
        log = folder / 'segments' / segment
        try:
            archived = log.with_suffix('.html').read_bytes()
        except FileNotFoundError:
            pass
        else:
            atomic_bytes(attachment, archived)
            return
        try:
            text = log.read_text(encoding='utf-8', errors='replace')
        except FileNotFoundError:
            pass
    outputs = [
        TimedOutput('summary', body, {'display_time': '—'}),
        TimedOutput('log', text or 'No execution log was recorded for this notification.', {'display_time': '—'}),
    ]
    document = HtmlCatcher(title=title, add_time_to_title=False).render_report(
        outputs, script_infos={'Source': 'Maintenance notification archive'},
    )
    atomic_bytes(attachment, document.encode('utf-8'))
