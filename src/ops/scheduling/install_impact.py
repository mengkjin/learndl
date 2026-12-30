"""Classify admission for effective scheduling policy and installed host resources."""
from __future__ import annotations

__all__ = [
    'PROTOCOL',
    'SAFE_IDLE_PARAMETERS',
    'safe_parameters',
    'classify',
    'publish', 'generation',
]

import hashlib
import json
from pathlib import Path

from src.shared.file_ops import atomic_json

PROTOCOL = 2
SAFE_IDLE_PARAMETERS = frozenset({
    'max_gpu_memory_percent', 'recovery_delay_seconds', 'recovery_min_available_memory_percent',
})


def safe_parameters(old, new):
    """List the changed online parameters only when everything else matches."""
    import copy

    before, after = copy.deepcopy(old or {}), copy.deepcopy(new or {})
    values = []
    for config in (before, after):
        idle = config.get('watchdog', {}).get('jobs', {}).get('idle_worklist', {})
        values.append({key: idle.pop(key) for key in SAFE_IDLE_PARAMETERS if key in idle})
    if before != after:
        return {}
    return {key: {'old': values[0].get(key), 'new': values[1].get(key)}
            for key in sorted(values[0].keys() | values[1].keys()) if values[0].get(key) != values[1].get(key)}


def _service_drift(changes, manifest):
    for name, change in changes.items():
        if (name.endswith('.service') and change['action'] == 'install'
                and change['actual'] != manifest.get('units', {}).get(name)):
            return name
    return None


def classify(plan, directory, *, changes=None):
    old_path, manifest_path = directory / 'installed.json', directory / 'manifest.json'
    result = dict(mode='exclusive', groups=None, reasons=[], protocol=PROTOCOL)
    def exclusive(reason):
        return dict(result, reasons=[reason])
    if not old_path.exists() or not manifest_path.exists():
        return exclusive('First installation requires exclusive admission')
    old, new = json.loads(old_path.read_text()), plan.get('config')
    manifest = json.loads(manifest_path.read_text())
    if not new or manifest.get('install_protocol') != PROTOCOL:
        return exclusive('Unknown installation protocol; migrate in an idle window')
    changes = changes or {}
    if any(change['action'] == 'repair_copy' for change in changes.values()):
        return exclusive('Installed worker files require repair')
    if name := _service_drift(changes, manifest):
        return exclusive('Installed service requires repair: ' + name)
    for name, before in manifest.get('units', {}).items():
        after = plan['units'].get(name)
        if name.endswith('.service') and after is not None:
            # Timer cadence may change the watchdog's own bounded service timeout.
            def stable(text):
                return [line for line in text.splitlines() if not line.startswith('TimeoutStartSec=')]
            if stable(before) != stable(after):
                return exclusive('Service execution environment changed: ' + name)
    if old.get('process_contracts') != new.get('process_contracts'):
        return exclusive('Worker contracts changed; drain old processes and preserve scheduler state')
    ignored = {'autofix_initialized', 'tasks', 'schedules', 'watchdog'}
    if {k: v for k, v in old.items() if k not in ignored} != {k: v for k, v in new.items() if k not in ignored}:
        return exclusive('Host, backend, timezone or scheduler protocol changed')
    if old['tasks'].keys() != new['tasks'].keys():
        return exclusive('Task registry changed')
    if old['watchdog'].get('units') != new['watchdog'].get('units'):
        return exclusive('Persistent service supervision changed')
    old_jobs, new_jobs = old['watchdog']['jobs'], new['watchdog']['jobs']
    for key in ('task_lifecycle', 'task_timeouts', 'autofix'):
        if old_jobs.get(key, {}).get('enabled') and not new_jobs.get(key, {}).get('enabled'):
            return exclusive('Disabling lifecycle supervision requires draining active tasks')
    for key in old_jobs.keys() | new_jobs.keys():
        online_fields = {'enabled', 'interval_seconds', 'priority'}
        if key == 'idle_worklist':
            online_fields.update(SAFE_IDLE_PARAMETERS)
        a, b = old_jobs.get(key, {}), new_jobs.get(key, {})
        if {k: v for k, v in a.items() if k not in online_fields} != \
           {k: v for k, v in b.items() if k not in online_fields}:
            return exclusive('Maintenance execution policy changed: ' + key)
    groups = set()
    for key, before in old['tasks'].items():
        after = new['tasks'][key]
        if {k: v for k, v in before.items() if k not in {'enabled', 'timeout_seconds', 'priority'}} != \
           {k: v for k, v in after.items() if k not in {'enabled', 'timeout_seconds', 'priority'}}:
            groups.update((before.get('channel', 'data'), after.get('channel', 'data'), 'manual'))
    if groups:
        return dict(result, groups=sorted(groups), reasons=['Task execution/lock policy changed'])
    return dict(result, mode='config', groups=[], reasons=['Only future scheduling policy changes'])


def generation(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def publish(directory, config):
    """An immutable snapshot plus one atomic pointer, also readable by old workers."""
    digest = generation(config)
    snapshots = directory / 'generations'
    snapshots.mkdir(exist_ok=True)
    target = snapshots / (digest + '.json')
    if target.is_symlink():
        raise RuntimeError(f'Configuration generation must be a regular file: {target}')
    if not target.exists():
        atomic_json(target, config)
    if not target.is_file() or generation(json.loads(target.read_text())) != digest:
        raise RuntimeError(f'Configuration generation failed verification: {target}')
    pointer = directory / 'installed.next'
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(Path('generations') / target.name)
    pointer.replace(directory / 'installed.json')
    if generation(json.loads((directory / 'installed.json').read_text())) != digest:
        raise RuntimeError(f'Active configuration does not match generation {digest}')
    return digest
