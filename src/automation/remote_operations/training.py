"""Register one-shot remote training through the ordinary worklist and idle worker."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import Literal

import portalocker
import yaml

from src.automation.artifact_exchange.core import Config
from src.shared.file_ops import real_tree

from .protocol import Pairing, ProtocolError, Request, canonical

__all__ = ['handle', 'validate_marker', 'training_options']

_Result = tuple[Literal['succeeded', 'unavailable', 'rejected'], dict[str, object]]


def _policy() -> dict:
    from src.proj import PATH

    path = real_tree(PATH.conf / 'automation' / 'remote_training.yaml')
    with path.open('rb') as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError('Remote training registry exceeds its limit')
    value = yaml.safe_load(data)
    if not isinstance(value, dict) or set(value) != {'plans'} or not isinstance(value['plans'], dict):
        raise ValueError('Invalid remote training registry')
    return value['plans']


def _source(plan: str, worklist: dict) -> tuple[Path, str, bool]:
    from src.proj.env.schedules import find_schedule_path, schedule_roots, schedule_stem

    label, _, reference = plan.partition('/')
    roots = dict(zip(('current', 'shared', 'linear'), schedule_roots()))
    name = schedule_stem(reference)
    path = find_schedule_path(reference, roots=[roots[label]]) if label in roots else None
    # Legacy worklist identities use a common stem. A relative reference must
    # also resolve unambiguously through the existing training entry point.
    if path is None or path != find_schedule_path(reference) or name in worklist['_blocked']:
        raise ValueError('Deployed training plan unavailable or ambiguous')
    listed = name in worklist['_sources']
    if listed and find_schedule_path(worklist['_sources'][name]['reference']) != path:
        raise ValueError('Worklist owns a different schedule with the same identity')
    return path, reference, listed


def _plan(plan: str, role: str, worklist: dict, policy: dict) -> tuple[str, str, dict, bool]:
    from src.res.model.runtime.config.config import ModelConfig
    from src.res.model.runtime.lifecycle import ModelLifecycle
    from src.res.model.workflow.worklist_state import WorklistState
    from src.proj import Proj
    from src.proj.env.schedules import schedule_stem

    entry = policy.get(plan)
    if (not isinstance(entry, dict) or set(entry) - {'roles', 'data_revision', 'worklist', 'prerequisites'}
            or not isinstance(entry.get('roles'), list) or role not in entry['roles']
            or not isinstance(entry.get('data_revision'), str) or not entry['data_revision']
            or len(entry['data_revision']) > 128):
        raise ValueError('Training plan is not approved')
    path, reference, listed = _source(plan, worklist)
    if listed:
        if entry.get('worklist') is not True or 'prerequisites' in entry:
            raise ValueError('Training plan requires its registered worklist entry')
        options = WorklistState.options(worklist, schedule_stem(reference), include_request=False)
    else:
        dependencies = entry.get('prerequisites')
        if ('worklist' in entry or not isinstance(dependencies, dict)
                or set(dependencies) - {'after', 'after_maintenance'}):
            raise ValueError('Standalone plan requires explicit prerequisites')
        options = {'resume': False, 'force': False} | WorklistState._options(dependencies)
        if options.get('after') and options['after'] not in worklist['_sources']:
            raise ValueError('Standalone prerequisite is unavailable')
    if options.get('force') or options.get('resume_build'):
        raise ValueError('Remote training cannot force a reset or select an old build')
    with Proj.silence:
        config = ModelConfig(schedule_name=reference, stage=options.get('stage', 0),
                             start=options.get('start'), end=options.get('end'), short_test=options.get('short_test'),
                             resume=0, selection=0)
    manager = ModelLifecycle(config.base_path.base)
    lifecycle = options.get('lifecycle')
    if manager.is_registered() or isinstance(lifecycle, dict) and lifecycle.get('stage') == 'production':
        raise ValueError('Production training is not a remote research plan')
    resolved = config.effective_configuration()
    model_dependencies = ModelLifecycle.dependencies(config, production=False)
    manifest = config.schedule_config.dataset_manifest
    manifest_digest = sha256(manifest.read_bytes()).hexdigest() if manifest else None
    values = {key: [{n: data['value'] for n, data in item.items()} for item in group]
              if isinstance(group, list) else {n: data['value'] for n, data in group.items()}
              for key, group in resolved.items() if key != 'schedule_inputs'}
    dependency_sources = {}
    if prior := options.get('after'):
        from src.proj.env.schedules import find_schedule_path
        earlier = worklist['_sources'][prior]
        earlier_path = find_schedule_path(earlier['reference'])
        if earlier_path is None:
            raise ValueError('Prerequisite schedule is unavailable')
        dependency_sources[prior] = [sha256(earlier_path.read_bytes()).hexdigest(), earlier['options']]
    fingerprint = sha256(canonical({
        'plan': plan, 'data_revision': entry['data_revision'], 'manifest': manifest_digest,
        'file': sha256(path.read_bytes()).hexdigest(), 'options': options, 'values': values,
        'dependencies': dependency_sources, 'model_dependencies': model_dependencies,
    })).hexdigest()
    return reference, fingerprint, options, listed


def _worklist() -> dict:
    from src.res.model.workflow.worklists import load

    worklist, _, errors = load(automatic=True)
    if errors:
        raise ValueError('Deployed worklist could not be verified')
    return worklist


def training_options(marker: dict) -> dict:
    """Return the approved options recorded with the remote request."""
    return marker['remote']['options']


def validate_marker(marker: dict, worklist: dict) -> None:
    """Recheck pairing, allowlist, configuration and source before enabling a run."""
    from src.res.model.workflow.worklists import load

    if 'remote' not in marker:
        return
    remote = marker['remote']
    config = Config.load()
    peer = Pairing.load(config, actor=remote['actor'])
    if peer.generation != remote['generation'] or peer.role != remote['role']:
        raise ValueError('Training request pairing no longer matches')
    current, _, errors = load(automatic=True)
    if errors:
        raise ValueError('Deployed worklist could not be verified')
    reference, digest, opts, _ = _plan(remote['plan'], peer.role, current, _policy())
    if (digest != remote['fingerprint'] or reference != marker['schedule_name'] or opts != remote['options']
            or bool(current['_sources'].get(Path(reference).name)) != bool(worklist['_sources'].get(Path(reference).name))):
        raise ValueError('Training request configuration changed')


def _deliveries(config: Config, model_path: object, runs: list[str]) -> list[dict[str, object]] | None:
    """Locate the exact original model-training publication ledgers."""
    from src.proj import PATH
    from src.res.model.runtime.core.model_path import ModelPath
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
    from src.res.model.workflow.worklist_state import WorklistState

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
                worklist = _worklist()
                validate_marker(registered, worklist)
                from src.automation.scheduling.research_pause import blocks_kind

                reason = ('research admission is paused' if blocks_kind('idle') else
                          WorklistState.wait_reason(worklist, state.schedule_name, training_options(registered)))
            except (OSError, ValueError):
                phase = 'configuration_changed'
    deliveries = _deliveries(config, outcome.get('model_path'), runs)
    if deliveries is None:
        reason = 'Original model identity is unavailable; check published delivery receipts by run ID'
    return 'succeeded', {'code': 'training_status', 'request_id': target, 'phase': phase,
                         'reason': None if reason is None else reason[:160], 'training_runs': runs,
                         'published_artifacts': deliveries or []}


def handle(config: Config, peer: Pairing, request: Request, now: float, database: sqlite3.Connection) -> _Result:
    from src.res.model.workflow.worklist_state import WorklistState

    if request['operation'] == 'training.status':
        return _status(config, peer, request, database)
    try:
        policy = _policy()
        if request['operation'] == 'training.catalog' and not policy:
            return 'succeeded', {'code': 'training_catalog', 'plans': [], 'next': None}
        worklist = _worklist()
        if request['operation'] == 'training.catalog':
            after = str(request['parameters'].get('after', ''))
            names = [name for name in sorted(policy) if isinstance(name, str) and name > after]
            plans = []
            for name in names[:8]:
                try:
                    _, fingerprint, _, _ = _plan(name, peer.role, worklist, policy)
                except (OSError, ValueError, KeyError, AssertionError):
                    continue
                plans.append({'plan': name, 'fingerprint': fingerprint})
            return 'succeeded', {'code': 'training_catalog', 'plans': plans, 'next': names[7] if len(names) > 8 else None}
        if request['operation'] != 'training.submit':
            raise ProtocolError('Unknown training operation')
        plan = str(request['parameters']['plan'])
        reference, fingerprint, options, listed = _plan(plan, peer.role, worklist, policy)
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
