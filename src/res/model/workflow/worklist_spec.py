"""Validate worklist entries and inspect their immutable schedule and request identifiers."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from src.proj import PATH
from src.proj.env.schedules import schedule_stem

__all__ = ['WorklistSpec']


class WorklistSpec:
    def __init__(self, schedule_name: str):
        self.root = PATH.lc_machine / 'schedule_worklist'
        self.reference = schedule_name
        schedule_name = schedule_stem(schedule_name)
        key = hashlib.sha256(schedule_name.encode()).hexdigest()
        self.path = self.root / f'{key}.json'
        self.schedule_name = schedule_name

    @staticmethod
    def _options(value: Mapping) -> dict[str, Any]:
        from src.res.model.lifecycle.manager import ModelLifecycle
        options = {key: value[key] for key in ('resume', 'force', 'short_test', 'start', 'end', 'stage') if key in value}
        for key in ('resume', 'force', 'short_test'):
            if key in options and type(options[key]) is not bool:
                raise ValueError(f'worklist {key} must be a YAML boolean')
        if 'stage' in options and (type(options['stage']) is not int or options['stage'] not in (0, 1, 2)):
            raise ValueError('worklist stage must be 0 (fit and test), 1 (fit only), or 2 (test only)')
        from datetime import datetime
        for key in ('start', 'end'):
            if key in options:
                if type(options[key]) is not int:
                    raise ValueError(f'worklist {key} must be a YYYYMMDD integer')
                try:
                    datetime.strptime(str(options[key]), '%Y%m%d')
                except ValueError as exc:
                    raise ValueError(f'Invalid worklist {key}: {options[key]}') from exc
        if 'mode' in value and value['mode'] not in ('auto', 'quick', 'sparse', 'full'):
            raise ValueError('worklist mode must be auto, quick, sparse or full')
        lifecycle = ModelLifecycle.training_options(options=value.get('lifecycle'))
        if 'mode' in value:
            if 'mode' in lifecycle and lifecycle['mode'] != value['mode']:
                raise ValueError('Conflicting worklist mode and lifecycle.mode')
            lifecycle['mode'] = value['mode']
        if lifecycle:
            options['lifecycle'] = lifecycle
        if 'resume_build' in value:
            from src.shared.model_provenance import validate_build

            build = value['resume_build']
            if (not isinstance(build, dict) or set(build) != {'model', 'name', 'fingerprint'}
                    or any(not isinstance(part, str) for part in build.values())):
                raise ValueError('worklist resume_build requires model, name and fingerprint strings')
            options['resume_build'] = validate_build(build)
        if 'after' in value:
            prerequisite = value['after']
            if not isinstance(prerequisite, str):
                raise ValueError('worklist after must name an earlier schedule in the same worklist')
            options['after'] = schedule_stem(prerequisite)
        if 'after_maintenance' in value:
            task = value['after_maintenance']
            if not isinstance(task, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', task):
                raise ValueError('worklist after_maintenance must name a continuous maintenance task')
            options['after_maintenance'] = task
        return options

    @classmethod
    def entries(cls, worklist: Mapping) -> dict[str, dict[str, Any]]:
        """Normalize string/dictionary entries once for manual and automatic runners.

        Item settings override global defaults. Identical repeats are deduplicated;
        conflicting duplicate schedules are rejected rather than run ambiguously.
        """
        if isinstance(worklist, Mapping) and '_sources' in worklist:
            return {name: source['options'] for name, source in worklist['_sources'].items()}
        if not isinstance(worklist, Mapping) or not isinstance(worklist.get('fit'), list):
            raise ValueError('worklist.fit must be a list of schedule names or mappings')
        defaults: dict[str, Any] = {'resume': False, 'force': False} | cls._options(worklist)
        entries: dict[str, dict[str, Any]] = {}
        allowed = {'name', 'resume', 'force', 'short_test', 'start', 'end', 'stage', 'mode', 'lifecycle',
                   'resume_build', 'after', 'after_maintenance'}
        for item in worklist['fit']:
            if isinstance(item, str):
                name, local = item, {}
            elif isinstance(item, Mapping):
                unknown = set(item) - allowed
                if unknown:
                    raise ValueError(f'Unknown worklist entry options: {sorted(unknown)}')
                name, local = item.get('name'), cls._options(item)
            else:
                raise ValueError('Each worklist entry must be a schedule string or mapping')
            if not isinstance(name, str) or not name.strip() or name != name.strip():
                raise ValueError('A worklist entry requires a nonempty schedule name')
            resolved = defaults | local
            lifecycle = dict(defaults.get('lifecycle', {})) | local.get('lifecycle', {})
            if lifecycle:
                resolved['lifecycle'] = lifecycle
            if resolved.get('start', 0) > resolved.get('end', 99991231):
                raise ValueError(f'worklist start exceeds end: {name}')
            if 'resume_build' in resolved and not resolved['resume']:
                raise ValueError(f'worklist resume_build requires resume: true for {name}')
            if 'after' in resolved and resolved['after'] not in {schedule_stem(prior) for prior in entries}:
                raise ValueError(f'worklist after must name an earlier schedule in the same worklist: {name}')
            if name in entries and entries[name] != resolved:
                raise ValueError(f'Conflicting worklist entries for schedule: {name}')
            entries[name] = resolved
        return entries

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

    @staticmethod
    def rerun_mark(worklist: dict | None) -> str:
        """Symbolic token for mail; missing or null is displayed as ``none``."""
        if not worklist or worklist.get('rerun_mark') is None:
            return 'none'
        value = worklist['rerun_mark']
        if isinstance(value, (dict, list)):
            raise ValueError('worklist rerun_mark must be a YAML scalar')
        return str(value)
