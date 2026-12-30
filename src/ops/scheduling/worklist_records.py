"""Durable worklist locks, local request markers and immutable remote outcomes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import portalocker

from src.proj import PATH
from src.proj.env.schedules import schedule_stem
from src.res.model.lifecycle.records import now, write_json
from src.res.model.workflow.worklist_spec import WorklistSpec

__all__ = ['WorklistRecord']


class WorklistRecord(WorklistSpec):
    def __init__(self, schedule_name: str):
        self.root = PATH.lc_machine / 'schedule_worklist'
        self.reference = schedule_name
        schedule_name = schedule_stem(schedule_name)
        key = hashlib.sha256(schedule_name.encode()).hexdigest()
        self.path = self.root / f'{key}.json'
        self.schedule_name = schedule_name

    def read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else None

    @property
    def request_path(self) -> Path:
        return self.root / 'requests' / self.path.name

    def remote_request_ended(self, marker: dict) -> bool:
        from src.ops.remote_operations.protocol import identifier

        identity = identifier(marker['id'])
        outcome = self.root / 'remote_outcomes' / f'{identity}.json'
        if outcome.is_file() and json.loads(outcome.read_text()).get('status') in ('success', 'stopped'):
            return True
        # Also handle older worklists and an interrupted outcome publication.
        state = self.read() or {}
        completed = state.get('revisions', {}).get('training_request', {})
        return state.get('status') in ('success', 'stopped') and completed.get('id') == identity

    def lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return portalocker.Lock(str(self.path.with_suffix('.lock')), mode='a', timeout=0)

    def pending_remote_request(self) -> dict:
        if not self.request_path.is_file():
            return {}
        marker = json.loads(self.request_path.read_text())
        if 'remote' not in marker:
            return {}
        return {} if self.remote_request_ended(marker) else marker

    @classmethod
    def requested_schedules(cls) -> list[str]:
        """Pending standalone requests, excluding successful matching request IDs.

        Completion uses saved state only, before any schedule YAML lookup. Callers
        merge this list with the current worklist, whose validation stays independent.
        Request markers remain on disk for idempotency and history.
        """
        root = PATH.lc_machine / 'schedule_worklist' / 'requests'
        names = []
        for path in sorted(root.glob('*.json')):
            request = json.loads(path.read_text())
            name = request.get('schedule_name')
            if isinstance(name, str) and name and cls(name).request_path == path and request.get('id'):
                if 'remote' in request and cls(name).remote_request_ended(request):
                    continue
                previous = cls(name).read() or {}
                completed_request = previous.get('revisions', {}).get('training_request', {})
                if previous.get('status') == 'success' and completed_request.get('id') == request['id']:
                    continue
                names.append(cls(name).schedule_name)
        return names

    def save(self, **data):
        record = {'schema_version': 1, 'schedule_name': self.schedule_name, 'updated_at': now(), **data}
        marker = data.get('revisions', {}).get('training_request', {})
        previous = self.read() or {}
        prior = previous.get('revisions', {}).get('training_request', {})
        if previous.get('status') == 'success' and 'remote' in prior and prior != marker:
            self._save_outcome(prior, previous)
        write_json(self.path, record)
        if 'remote' in marker:
            self._save_outcome(marker, record)

    def _save_outcome(self, marker: dict, record: dict) -> None:
        from src.ops.remote_operations.protocol import identifier

        identity = identifier(marker['id'])
        file = self.root / 'remote_outcomes' / f'{identity}.json'
        if file.is_file() and json.loads(file.read_text()).get('status') in ('success', 'stopped'):
            return
        write_json(file, {key: record[key] for key in ('status', 'model_path', 'training_run_ids', 'updated_at')
                          if key in record})
