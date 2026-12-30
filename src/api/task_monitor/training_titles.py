"""Viewer-side display names for attempts of a scheduled training run."""
from __future__ import annotations

import json
import time
from collections import defaultdict

from src.ops.tasks.training_evidence import is_production_update_script, log_evidence
from src.shared.file_ops import atomic_json

__all__ = ['TrainingTitles']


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
