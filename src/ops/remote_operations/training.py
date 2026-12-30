"""Register one-shot remote training through the ordinary worklist and idle worker."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import Literal

import portalocker
import yaml

from src.ops.artifact_exchange.core import Config
from src.shared.file_ops import real_tree

from .protocol import Pairing, ProtocolError, Request
from . import training_policy

__all__ = ['handle']

_Result = tuple[Literal['succeeded', 'unavailable', 'rejected'], dict[str, object]]


def _deliveries(config: Config, model_path: object, runs: list[str]) -> list[dict[str, object]] | None:
    """Locate the exact original model-training publication ledgers."""
    from src.proj import PATH
    from src.res.model.core.model_path import ModelPath
    from src.shared.model_provenance import metadata_path, read_properties

    if not isinstance(model_path, str) or not runs:
        return []
    try:
        base = real_tree(Path(model_path))
        if not base.is_relative_to(real_tree(PATH.model)):
            return []
        build = read_properties(metadata_path(base, 'property.jsonl'))['build']
        model = ModelPath(base).full_name
        results = []
        for run in runs:
            key = sha256(json.dumps([2, config.source_host, 'model_training', run,
                                     'model_training', model, build['fingerprint']],
                                    sort_keys=True).encode()).hexdigest()
            file = real_tree(config.state / 'outbox' / key / 'delivery.json')
            if not file.is_file():
                continue
            record = json.loads(file.read_text())
            if record['manifest']['run_id'] == run and record.get('status') == 'published':
                results.append({'artifact_id': record['id'], 'run_id': run, 'build': build['name']})
        return results
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        return None


def _status(config: Config, peer: Pairing, request: Request, database: sqlite3.Connection) -> _Result:
    from src.ops.scheduling.worklist_state import WorklistState

    target = request['parameters']['request_id']
    row = database.execute('SELECT receipt FROM remote_receipt WHERE actor=? AND request_id=?',
                           (peer.actor, target)).fetchone()
    result = json.loads(row[0])['result'] if row else {}
    if result.get('code') != 'training_registered' or result.get('generation') != peer.generation:
        return 'unavailable', {'code': 'training_request_not_found'}
    state = WorklistState(result['reference'])
    prior = state.read() or {}
    mark = prior.get('revisions', {}).get('training_request', {})
    if mark.get('id') == target and 'remote' in mark and prior.get('status') in ('running', 'paused', 'failed'):
        try:
            with state.lock():
                prior = state.read() or {}
                if prior.get('revisions', {}).get('training_request') == mark:
                    state.settle_remote_stop(mark, prior)
                    prior = state.read() or {}
        except portalocker.LockException:
            pass
    phase = 'waiting'
    reason = None
    runs = []
    history = real_tree(state.root / 'remote_outcomes' / (str(target) + '.json'))
    outcome = json.loads(history.read_text()) if history.is_file() else {}
    if outcome.get('status') not in ('success', 'stopped') and prior.get('revisions', {}).get('training_request', {}).get('id') == target:
        outcome = prior
    if outcome:
        phase = outcome.get('status', 'waiting')
        runs = [run for run in outcome.get('training_run_ids', []) if isinstance(run, str)][:16]
    elif not state.request_path.is_file():
        phase = 'needs_review'
    else:
        registered = json.loads(state.request_path.read_text())
        if registered.get('id') != target:
            phase = 'superseded'
        else:
            try:
                worklist = training_policy.approved_worklist()
                training_policy.validate_marker(registered, worklist)
                from src.ops.scheduling.research_pause import blocks_kind

                reason = ('research admission is paused' if blocks_kind('idle') else
                          WorklistState.wait_reason(worklist, state.schedule_name, training_policy.training_options(registered)))
            except (OSError, ValueError):
                phase = 'configuration_changed'
    deliveries = _deliveries(config, outcome.get('model_path'), runs)
    if deliveries is None:
        reason = 'Original model identity is unavailable; check published delivery receipts by run ID'
    return 'succeeded', {'code': 'training_status', 'request_id': target, 'phase': phase,
                         'reason': None if reason is None else reason[:160], 'training_runs': runs,
                         'published_artifacts': deliveries or []}


def handle(config: Config, peer: Pairing, request: Request, now: float, database: sqlite3.Connection) -> _Result:
    from src.ops.scheduling.worklist_state import WorklistState

    if request['operation'] == 'training.status':
        return _status(config, peer, request, database)
    try:
        policy = training_policy.registry()
        if request['operation'] == 'training.catalog' and not policy:
            return 'succeeded', {'code': 'training_catalog', 'plans': [], 'next': None}
        worklist = training_policy.approved_worklist()
        if request['operation'] == 'training.catalog':
            after = str(request['parameters'].get('after', ''))
            names = [name for name in sorted(policy) if isinstance(name, str) and name > after]
            plans = []
            for name in names[:8]:
                try:
                    _, fingerprint, _, _ = training_policy.resolve_plan(name, peer.role, worklist, policy)
                except (OSError, ValueError, KeyError, AssertionError):
                    continue
                plans.append({'plan': name, 'fingerprint': fingerprint})
            return 'succeeded', {'code': 'training_catalog', 'plans': plans, 'next': names[7] if len(names) > 8 else None}
        if request['operation'] != 'training.submit':
            raise ProtocolError('Unknown training operation')
        plan = str(request['parameters']['plan'])
        reference, fingerprint, options, listed = training_policy.resolve_plan(plan, peer.role, worklist, policy)
        if fingerprint != request['parameters']['fingerprint']:
            return 'rejected', {'code': 'training_plan_changed'}
        remote = {'actor': peer.actor, 'role': peer.role, 'generation': peer.generation,
                  'plan': plan, 'options': options, 'fingerprint': fingerprint, 'registered_at': request['created_at']}
        WorklistState(reference).request_training(request['id'], allow_unlisted=not listed, remote=remote)
        return 'succeeded', {'code': 'training_registered', 'reference': reference, 'plan': plan,
                             'generation': peer.generation, 'registered_at': now}
    except portalocker.LockException:
        # Keep the same authenticated request eligible for retry after the worklist lock clears.
        raise OSError('Training registration is busy') from None
    except (FileNotFoundError, ValueError, KeyError, yaml.YAMLError, AssertionError):
        return 'rejected', {'code': 'training_not_eligible'}
