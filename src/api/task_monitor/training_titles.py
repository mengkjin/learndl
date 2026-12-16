"""Viewer-side display names for attempts of a scheduled training run."""
from __future__ import annotations

import html
import json
import re
import time
from collections import defaultdict

from src.automation.scheduling.config import entrypoint_filename_pattern
from src.shared.file_ops import atomic_json

__all__ = ['is_schedule_script', 'is_production_update_script', 'HEAD_BYTES', 'TAIL_BYTES',
           'read_local_evidence', 'log_evidence', 'TrainingTitles']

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


class TrainingTitles:
    def __init__(self, path):
        self.path = path
        self.retry = {}
        self.derived = {}
        self.dirty = False
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            hosts = data['hosts']
            self.attempts = hosts if data['version'] == 1 and isinstance(hosts, dict) else {}
        except (OSError, ValueError, TypeError, KeyError):
            self.attempts = {}

    def observe(self, host, row, scheduler, read=None, *, evidence=None):
        """Record bounded log evidence. A missing synced range can be retried."""
        task_id = row['task_id']
        key = (host, task_id)
        previous = self.attempts.get(host, {}).get(task_id, {})
        scheduler_id = scheduler.removeprefix('managed:scheduler:') if scheduler else None
        status = row['status']
        paused = status == 'paused'
        retry = self.retry.get(key)
        now = time.monotonic()
        model = previous.get('model')
        resuming = previous.get('resuming')
        ticket = previous.get('resume_ticket')
        confirmed_model = previous.get('confirmed_model', False)
        complete = confirmed_model and resuming is not None and (not paused or ticket)
        waiting = retry and retry[0] == status and retry[1] > now
        if not complete and not waiting:
            if evidence is None:
                if read is None:
                    raise TypeError('Training titles require evidence or a log reader')
                evidence = log_evidence(*read(paused), production=is_production_update_script(row['script']))
            if evidence['confirmed_model'] or not model:
                model = evidence['model'] or model
                confirmed_model = evidence['confirmed_model'] or confirmed_model
            if evidence['resuming'] is not None:
                resuming = evidence['resuming']
            if paused and evidence['resume_ticket']:
                ticket = evidence['resume_ticket']
            self.retry[key] = status, now + 15
        if not model:
            return
        current = dict(model=model, confirmed_model=confirmed_model, resuming=resuming, resume_ticket=ticket,
                       scheduler=scheduler_id or previous.get('scheduler'), status=status,
                       start=row['start_time'] or 0, end=row.get('end_time'))
        if current != previous:
            self.attempts.setdefault(host, {})[task_id] = current
            self.derived.pop(host, None)
            self.dirty = True

    def save(self):
        if self.dirty:
            try:
                atomic_json(self.path, {'version': 1, 'hosts': self.attempts})
            except OSError as exc:
                from src.proj.log import Logger
                Logger.warning(f'Could not persist training titles at {self.path}: {exc}')
            else:
                self.dirty = False
        now = time.monotonic()
        self.retry = {key: retry for key, retry in self.retry.items() if retry[1] > now}

    def titles(self, host):
        if host in self.derived:
            return self.derived[host]
        by_model = defaultdict(list)
        for task_id, attempt in self.attempts.get(host, {}).items():
            by_model[attempt['model']].append((task_id, attempt))
        titles = {}
        for model, attempts in by_model.items():
            attempts.sort(key=lambda item: (item[1]['start'], item[0]))
            chains = []
            for task_id, attempt in attempts:
                eligible = [chain for chain in chains if chain[-1][1]['status'] == 'paused'
                            and chain[-1][1]['end'] is not None
                            and chain[-1][1]['end'] <= attempt['start']]
                exact = [chain for chain in eligible if attempt.get('scheduler')
                         and chain[-1][1].get('resume_ticket') == attempt['scheduler'].lower()]
                candidates = exact or (eligible if attempt['resuming'] is True and attempt['start'] else [])
                if len(candidates) == 1 and attempt['resuming'] is not False:
                    candidates[0].append((task_id, attempt))
                else:
                    chains.append([(task_id, attempt)])
            for chain in chains:
                for number, (task_id, _) in enumerate(chain, 1):
                    titles[task_id] = model if number == len(chain) else f'{model} - {number}'
        self.derived[host] = titles
        return titles
