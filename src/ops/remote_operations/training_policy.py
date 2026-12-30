"""Verify a remote training request against the deployed registry and local model sources."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import yaml

from src.ops.artifact_exchange.core import Config
from src.shared.file_ops import real_tree
from .protocol import Pairing, canonical

__all__ = ['registry', 'resolve_plan', 'approved_worklist', 'training_options', 'validate_marker']


def registry() -> dict:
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


def resolve_plan(plan: str, role: str, worklist: dict, policy: dict) -> tuple[str, str, dict, bool]:
    from src.res.model.config.config import ModelConfig
    from src.res.model.lifecycle.manager import ModelLifecycle
    from src.res.model.workflow.worklist_spec import WorklistSpec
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
        options = WorklistSpec.declared_options(worklist, schedule_stem(reference))
    else:
        dependencies = entry.get('prerequisites')
        if ('worklist' in entry or not isinstance(dependencies, dict)
                or set(dependencies) - {'after', 'after_maintenance'}):
            raise ValueError('Standalone plan requires explicit prerequisites')
        options = {'resume': False, 'force': False} | WorklistSpec.entry_options(dependencies)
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


def approved_worklist() -> dict:
    from src.ops.scheduling.worklists import load

    worklist, _, errors = load(automatic=True)
    if errors:
        raise ValueError('Deployed worklist could not be verified')
    return worklist


def training_options(marker: dict) -> dict:
    """Return the approved options recorded with the remote request."""
    return marker['remote']['options']


def validate_marker(marker: dict, worklist: dict) -> None:
    """Recheck pairing, allowlist, configuration and source before enabling a run."""
    if 'remote' not in marker:
        return
    remote = marker['remote']
    config = Config.load()
    peer = Pairing.load(config, actor=remote['actor'])
    if peer.generation != remote['generation'] or peer.role != remote['role']:
        raise ValueError('Training request pairing no longer matches')
    current = approved_worklist()
    reference, digest, opts, _ = resolve_plan(remote['plan'], peer.role, current, registry())
    if (digest != remote['fingerprint'] or reference != marker['schedule_name'] or opts != remote['options']
            or bool(current['_sources'].get(Path(reference).name)) != bool(worklist['_sources'].get(Path(reference).name))):
        raise ValueError('Training request configuration changed')
