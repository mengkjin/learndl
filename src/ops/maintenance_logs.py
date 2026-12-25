"""Capture maintenance console output and render portable HTML mail attachments."""
from __future__ import annotations

__all__ = ['NightCapture', 'mirror_console', 'night_log', 'capture_night', 'save_crash_log', 'html_report', 'conflict_summary']

from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
import sqlite3
import os
import re
from collections import Counter
from html import unescape
from pathlib import Path
import sys
from time import time
from typing import TextIO
from uuid import uuid4

from src.shared.file_ops import atomic_bytes


_CONFLICT = re.compile(
    r'Financial PIT conflict (?P<field>[\w/]+) secid=(?P<secid>\d+) end=(?P<end>\d+) ann=(?P<day>\d+)'
    r'(?: candidates=(?P<values>\([^\n]*?\)))?'
    r'(?: asof=(?P<boundary>\d{8}))?(?: factor=(?P<factor>\w+))?'
    r'(?: review=(?P<review>\w+))?'
)
_KNOWN = re.compile(r'Known PIT observations \| keys=\d+ hits=(\d+)')


def conflict_summary(path: Path, *, db: sqlite3.Connection | None = None) -> str:
    """Count distinct filing fields in the current segment, including resumed work."""
    fields: dict[tuple[str, str, str, str], set[str]] = {}
    records = 0
    events: Counter[str] = Counter()
    latest: dict[str, str] = {}
    reviews: Counter[str] = Counter()
    transitions: set[str] = set()
    archived = 0
    impacts: set[str] = set()
    incomplete = False
    try:
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                if 'Known PIT observations' in line:
                    archived += sum(map(int, _KNOWN.findall(line)))
                if 'Financial PIT conflict' not in line:
                    continue
                line = unescape(re.sub(r'<[^>]*>|\x1b\[[0-9;]*m', '', line))
                if not _CONFLICT.search(line):
                    incomplete = True
                for match in _CONFLICT.finditer(line):
                    key = (match['field'], match['secid'], match['end'], match['day'])
                    candidates = fields.setdefault(key, set())
                    if match['values']:
                        candidates.add(match['values'])
                    else:
                        incomplete = True
                    scope = '/'.join((*key, match['boundary'] or '', match['factor'] or ''))
                    events[scope] += 1
                    state = match['values'] or ''
                    if reason := match['review']:
                        reviews[reason] += 1
                        state += f' review={reason}'
                    if scope in latest and latest[scope] != state:
                        transitions.add(scope)
                    latest[scope] = state
                    if match['factor']:
                        impacts.add(match['factor'])
                    records += 1
    except OSError:
        return 'Financial PIT conflict scan unavailable. Check the original maintenance log.'
    routine = f'Known PIT hits summarized={archived}, pending review in conflicts.sqlite.' if archived else ''
    if not fields:
        return 'Financial PIT conflict scan incomplete. Check log format.' if incomplete else routine
    new = 0
    if db is not None:
        for scope, hits in events.items():
            candidates = latest[scope]
            old = db.execute('SELECT candidates FROM pit_notice_state WHERE scope=?', (scope,)).fetchone()
            new += int(old is None or old[0] != candidates or scope in transitions)
            db.execute('INSERT INTO pit_notice_state VALUES (?,?,?) ON CONFLICT(scope) DO UPDATE SET '
                       'candidates=excluded.candidates,hits=hits+excluded.hits', (scope, candidates, hits))
    counts = Counter(key[0] for key in fields)
    stocks = len({key[1] for key in fields})
    changed = sum(len(values) > 1 for values in fields.values())
    filings = {(field.split('/')[0], stock, end, day) for field, stock, end, day in fields}
    examples = ', '.join(f'{table} {stock}/{end}/{day}' for table, stock, end, day in sorted(filings)[:3])
    repeat = db is not None and not (new or changed or incomplete)
    title = 'Repeated PIT observations' if repeat else 'Financial PIT conflicts in this segment'
    status = f'new or changed contexts={new}' if db is not None else 'active segment'
    if incomplete:
        status += ', incomplete parsing'
    if reviews:
        status += ', review warnings ' + ', '.join(f'{k}={v}' for k, v in sorted(reviews.items()))
    return (f'{title} — distinct={len(fields)}, securities={stocks}, '
            f'warnings={records}, candidate changes={changed}, filings={len(filings)}, {status}, '
            f'factor contexts={len(impacts)}. Pending review.\n'
            + ', '.join(f'{k}={v}' for k, v in sorted(counts.items())) + f'\nSamples — {examples}'
            + (f'\n{routine}' if routine else ''))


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
