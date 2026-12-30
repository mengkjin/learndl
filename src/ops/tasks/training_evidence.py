"""Identify scheduled and production runs from bounded task log evidence."""
from __future__ import annotations

import html
import re

from src.ops.scheduling.config import entrypoint_filename_pattern

__all__ = [
    'is_schedule_script', 'is_production_update_script', 'HEAD_BYTES', 'TAIL_BYTES',
    'read_local_evidence', 'log_evidence', 'captured_script', 'SCHEDULE_TASK_ID', 'SCHEDULE_LOG_PREFIX_BYTES',
]

_SCRIPT = re.compile(entrypoint_filename_pattern('schedule_model'))
_PRODUCTION = re.compile(entrypoint_filename_pattern('production_model_update'))
HEAD_BYTES = 32 * 1024
TAIL_BYTES = 16 * 1024
_PAUSED = re.compile(r'Paused after [^\r\n]+?\. Resume ID: ([0-9a-f]{32})\b', re.I)
_MODEL = re.compile(r'\bModel Name\s*:\s*([\w.-]+)(?=\s|$)')
_SCHEDULE = re.compile(r'Using schedule name ["\']([^"\'\r\n]+)["\'] to load config')
_RESUMING = re.compile(r'\bResuming\s*:\s*(True|False)\b')
_PRODUCTION_MODELS = re.compile(r'(?:Due models|Updated models|Already updated|already updated before repair):[ \t]*([^\r\n]+)')
_MODEL_IDENTIFIER = re.compile(r'[\w.@-]+')
SCHEDULE_LOG_PREFIX_BYTES = 8192
SCHEDULE_TASK_ID = re.compile(rf'4_train/{entrypoint_filename_pattern("schedule_model")}@[0-9]+(?:@[0-9]+)?')
_SCHEDULE_CAPTURE = re.compile(
    rb'CrashProtectorCatcher (?:>>|&gt;&gt;) task_id="(' + SCHEDULE_TASK_ID.pattern.encode('ascii') + rb')", Capturing Start'
)


def captured_script(prefix):
    matches = set(_SCHEDULE_CAPTURE.findall(prefix))
    return next(iter(matches)).decode('ascii') if len(matches) == 1 else None


def _filename(script: str | None) -> str:
    return (script or '').replace('\\', '/').rsplit('/', 1)[-1]


def is_schedule_script(script: str | None) -> bool:
    return _SCRIPT.fullmatch(_filename(script)) is not None


def is_production_update_script(script: str | None) -> bool:
    return _PRODUCTION.fullmatch(_filename(script)) is not None


def _plain(text):
    text = re.sub(r'<br\b[^>]*>', '\n', text or '', flags=re.I)
    return html.unescape(re.sub(r'<[^>\n]+>', '', text))


def read_local_evidence(paths, *, paused, production=False):
    for path in paths:
        if path.suffix.lower() not in {'.md', '.log', '.txt', '.html', '.htm'}:
            continue
        try:
            with path.open('rb') as stream:
                head = stream.read(HEAD_BYTES).decode('utf-8', errors='replace')
                tail = ''
                if paused or production:
                    stream.seek(max(0, stream.seek(0, 2) - TAIL_BYTES))
                    tail = stream.read(TAIL_BYTES).decode('utf-8', errors='replace')
                if production and log_evidence(head, tail, production=True)['model']:
                    return head, tail
                if not production and (_MODEL.search(_plain(head)) or _SCHEDULE.search(_plain(head))):
                    return head, tail
        except OSError:
            continue
    return '', ''


def log_evidence(head, tail, *, production=False):
    head = _plain(head)
    if production:
        output = head + '\n' + _plain(tail)
        names = dict.fromkeys(
            name for match in _PRODUCTION_MODELS.findall(output)
            for item in match.rstrip().removesuffix('.').split(',')
            if (name := item.strip()) != 'none' and _MODEL_IDENTIFIER.fullmatch(name)
        )
        model = ', '.join(names or dict.fromkeys(_MODEL.findall(output))) or None
        return dict(model=model, confirmed_model=bool(model), resuming=False, resume_ticket=None)
    names = set(_MODEL.findall(head))
    schedule = _SCHEDULE.search(head)
    resume = _RESUMING.search(head)
    pause = _PAUSED.search(_plain(tail) or head) or _PAUSED.search(head)
    model = next(iter(names)) if len(names) == 1 else None
    if not names and schedule:
        model = schedule[1].rsplit('/', 1)[-1]
    return dict(model=model, confirmed_model=len(names) == 1, resuming=resume[1] == 'True' if resume else None,
                resume_ticket=pause[1].lower() if pause else None)
