"""Worklist completion policy; general training history lives separately."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any
from collections.abc import Mapping

import portalocker

from src.proj import PATH
from src.proj.env.schedules import schedule_stem
from src.res.model.runtime.training_history import now, write_json

__all__ = ['WorklistState', 'AutomaticDeferred']


class AutomaticDeferred(Exception):
    """No automatic training was attempted; reconsider on a later poll."""



class WorklistState:
    def __init__(self, schedule_name: str):
        self.root = PATH.lc_machine / 'schedule_worklist'
        self.reference = schedule_name
        schedule_name = schedule_stem(schedule_name)
        key = hashlib.sha256(schedule_name.encode()).hexdigest()
        self.path = self.root / f'{key}.json'
        self.schedule_name = schedule_name

    @staticmethod
    def _options(value: Mapping) -> dict[str, Any]:
        from src.res.model.runtime.lifecycle import ModelLifecycle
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

    @classmethod
    def options(cls, worklist: Mapping, name: str, *, include_request: bool = True) -> dict[str, Any]:
        """Standalone requests inherit global options without requiring a list entry."""
        if name and '_sources' in worklist:
            name = schedule_stem(name)
        if name and include_request:
            marker = cls(name).pending_remote_request()
            if marker:
                from src.ops.remote_operations.training import training_options

                return training_options(marker)
        return cls.entries(worklist).get(name, {'resume': False, 'force': False} | cls._options(worklist))

    @classmethod
    def prerequisite_ready(cls, worklist: dict, name: str, prerequisite: str) -> bool:
        """A prior success applies only to the current worklist and schedule revisions."""
        if prerequisite == name or prerequisite in worklist['_blocked'] or prerequisite not in worklist['_sources']:
            return False
        state = cls(prerequisite).read() or {}
        if state.get('status') != 'success':
            return False
        try:
            return state.get('revisions') == cls.revisions(prerequisite, worklist=worklist)
        except (FileNotFoundError, ValueError):
            return False

    @classmethod
    def wait_reason(cls, worklist: dict, name: str, entry: Mapping, *, automatic: bool = True,
                    continuing: bool = False) -> str | None:
        """Share admission checks between idle selection, worklist execution and status."""
        # Only entries declared by this file inherit its minimum. An admitted fit can continue.
        if automatic and not continuing:
            source = worklist['_sources'].get(name)
            if source and (required := source['doc'].get('min_code_version')):
                from src.ops.version_patch import version_key
                from src.proj import Proj

                if version_key(Proj.version) < version_key(required):
                    return f'Waiting for code version >= {required} (current {Proj.version})'
        if (prior := entry.get('after')) and not cls.prerequisite_ready(worklist, name, prior):
            return f'Waiting for successful worklist entry [{prior}] before [{name}]'
        # A paused fit already passed admission. Keep its existing continuation ticket valid.
        if not continuing and (task := entry.get('after_maintenance')):
            from src.ops.maintenance_work import continuous_wait_reason

            return continuous_wait_reason(task)
        return None

    def lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return portalocker.Lock(str(self.path.with_suffix('.lock')), mode='a', timeout=0)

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

    def pending_remote_request(self) -> dict:
        if not self.request_path.is_file():
            return {}
        marker = json.loads(self.request_path.read_text())
        if 'remote' not in marker:
            return {}
        return {} if self.remote_request_ended(marker) else marker

    def request_training(self, request_id: str, *, allow_unlisted: bool = False, remote: dict | None = None):
        """Request this schedule after maintenance; the idle worker owns GPU execution.

        A stable ID is idempotent and changes only this schedule's revision.
        Keep the marker after completion so removing it cannot trigger another run.
        allow_unlisted enables an explicit standalone experiment without editing the worklist.
        """
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('A nonempty training request ID is required')
        from src.res.model.workflow.worklists import load
        worklist, _, errors = load(automatic=True) if remote is not None else load()
        if remote is not None and errors:
            raise ValueError('Cannot verify automatic worklist')
        if self.schedule_name in worklist['_blocked']:
            raise ValueError(f'Worklist entry is blocked: {self.schedule_name}')
        if not allow_unlisted and self.schedule_name not in self.entries(worklist):
            raise ValueError(f'Schedule [{self.schedule_name}] is not in the training worklist')
        from src.res.model.runtime.config.config import ScheduleConfig
        from .worklists import reference_for
        configured = reference_for(worklist, self.schedule_name)
        target = self.reference if '/' in self.reference else configured
        path = ScheduleConfig.find_path(name=target)
        if path is None:
            raise FileNotFoundError(f'Schedule config missing: {target}')
        if self.schedule_name in self.entries(worklist) and ScheduleConfig.find_path(name=configured) != path:
            raise ValueError(f'Schedule request {target} conflicts with worklist {configured}')
        request: dict[str, Any] = {'id': request_id}
        if allow_unlisted or remote is not None:
            from src.proj.env.schedules import schedule_roots, schedule_source
            request['schedule_name'] = (
                schedule_source(path).split('/', 1)[1]
                if any(path.is_relative_to(root) for root in schedule_roots()) else target
            )
        if remote is not None:
            request['remote'] = remote
        with self.lock():
            previous = json.loads(self.request_path.read_text()) if self.request_path.is_file() else {}
            if remote is not None:
                self._record_remote_intent(request, previous, worklist)
            elif self.pending_remote_request() and previous.get('id') != request_id:
                raise ValueError('A remote training request already owns this worklist entry')
            if previous.get('id') == request_id:
                previous_reference = previous.get('schedule_name', configured)
                if ScheduleConfig.find_path(name=previous_reference) != path:
                    raise ValueError(f'Training request {request_id} is already bound to {previous_reference}')
                if remote is not None and previous != request:
                    raise ValueError('Remote training identity has different content')
                if not allow_unlisted or 'schedule_name' in previous:
                    return previous
            if previous != request:
                write_json(self.request_path, request)
        return request

    def _record_remote_intent(self, request: dict, previous: dict, worklist: dict) -> None:
        from src.ops.remote_operations.protocol import identifier
        from src.ops.remote_operations.training import validate_marker

        identity = identifier(request['id'])
        intent = self.root / 'remote_intents' / (identity + '.json')
        validate_marker(request, worklist)
        if intent.is_file():
            existing = json.loads(intent.read_text())
            if (existing['request'] != request or
                    previous.get('id') not in (identity, existing.get('replaces'))):
                raise ValueError('Remote training intent has already been superseded')
            return
        if previous and previous.get('id') != identity:
            state = self.read() or {}
            same_run = state.get('revisions', {}).get('training_request', {}).get('id') == previous.get('id')
            if 'remote' in previous:
                self.settle_remote_stop(previous, state)
                completed = self.remote_request_ended(previous)
            else:
                completed = same_run and state.get('status') == 'success'
            retired = False
            if not completed and 'remote' in previous and not (same_run and state.get('status') in ('running', 'paused')):
                try:
                    validate_marker(previous, worklist)
                except (FileNotFoundError, ValueError):
                    retired = True
            if not completed and not retired:
                raise ValueError('A pending worklist request already owns this schedule')
        write_json(intent, {'request': request, 'replaces': previous.get('id')})

    def settle_remote_stop(self, marker: dict, record: dict) -> None:
        """Project a settled operator stop for the exact durable request under the worklist lock."""
        if self.remote_request_ended(marker):
            return
        from src.ops.scheduling.runtime import RunStore

        if record.get('revisions', {}).get('training_request') != marker:
            return
        runs = RunStore().owned('idle_worklist')
        latest = next((run for run in reversed(runs)
                       if run.get('revisions', {}).get('training_request') == marker), None)
        if (latest and latest.get('phase') in ('killed', 'cancelled') and latest.get('finished_at')
                and latest.get('operator_stop') and latest.get('suppress_auto_recovery')):
            self.save(**({key: value for key, value in record.items() if key != 'updated_at'} | {'status': 'stopped'}))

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

    def archived_factorseq_revisions(self, ticket: dict, worklist: dict) -> dict:
        """Verify a retired worklist fit without making the archive a schedule search root."""
        from src.proj.env.schedules import find_schedule_path

        name = self.schedule_name
        paused = ticket['worklist']
        revisions = paused['revisions']
        archive = PATH.sched_archive / f'{name}.yaml'
        reset = self.root / 'reset.json'
        generation = {'generation': json.loads(reset.read_text())['generation']} if reset.exists() else None
        if (not name.startswith('factorseq_') or paused['name'] != name
                or ticket.get('schedule_name') not in (name, f'factorseq/{name}')
                or name in worklist['_blocked'] or name in worklist['_sources'] or find_schedule_path(name)
                or self.request_path.exists() or 'training_request' in revisions
                or generation != revisions.get('reset_generation') or not archive.is_file()
                or hashlib.sha256(archive.read_bytes()).hexdigest() != revisions['schedule']['sha256']):
            raise AutomaticDeferred('Retired FactorSeq checkpoint no longer matches its archived schedule')
        return revisions

    @staticmethod
    def revisions(schedule_name: str, *, worklist=None):
        from src.res.model.runtime.config.config import ScheduleConfig
        from .schedule_revision import schedule_revision
        from .worklists import load, reference_for, revision_for

        if worklist is None:
            worklist, _, _ = load()
        name = schedule_stem(schedule_name)
        if name in worklist['_blocked']:
            raise ValueError(f'Worklist entry is blocked: {name}')
        reference = reference_for(worklist, schedule_name)
        path = ScheduleConfig.find_path(name=reference)
        if path is None:
            raise FileNotFoundError(f'Schedule config missing: {reference}')
        revisions = {'worklist': revision_for(worklist, name), 'schedule': schedule_revision(path)}
        reset_path = PATH.lc_machine / 'schedule_worklist' / 'reset.json'
        if reset_path.exists():
            revisions['reset_generation'] = {'generation': json.loads(reset_path.read_text())['generation']}
        request_path = WorklistState(schedule_name).request_path
        if request_path.exists():
            marker = json.loads(request_path.read_text())
            if 'remote' in marker:
                state = WorklistState(name)
                if state.remote_request_ended(marker):
                    # Keep the exact completed version stable, but never attach its
                    # request ID to a later Git revision or reset.
                    prior = state.read() or {}
                    if prior.get('revisions') == {**revisions, 'training_request': marker}:
                        revisions['training_request'] = marker
                    return revisions
                from src.ops.remote_operations.training import validate_marker

                try:
                    validate_marker(marker, worklist)
                except (OSError, ValueError, KeyError, AssertionError) as exc:
                    raise ValueError('Registered remote training is no longer eligible') from exc
            revisions['training_request'] = marker
        return revisions

    @staticmethod
    def rerun_mark(worklist: dict | None) -> str:
        """Symbolic token for mail; missing or null is displayed as ``none``."""
        if not worklist or worklist.get('rerun_mark') is None:
            return 'none'
        value = worklist['rerun_mark']
        if isinstance(value, (dict, list)):
            raise ValueError('worklist rerun_mark must be a YAML scalar')
        return str(value)

    @staticmethod
    def decision(previous, revisions, *, force: bool, resume: bool):
        """Return run/skip reason and effective resume; no time-based policy."""
        if (previous and previous.get('status') == 'stopped'
                and previous.get('revisions') == revisions and 'remote' in revisions.get('training_request', {})):
            return 'completed', resume
        if force:
            return 'forced', resume
        if not previous or previous['status'] != 'success':
            return 'no successful completion', resume
        if previous['revisions'] != revisions:
            return 'worklist or schedule changed', resume
        return 'completed', resume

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
