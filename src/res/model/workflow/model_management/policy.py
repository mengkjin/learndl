"""Server-side safeguards and read-only status for model management."""
from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path

from src.ops.artifact_exchange.model_builds import load
from src.shared.file_ops import atomic_json, real_tree
from src.shared.model_provenance import metadata_path, read_properties

__all__ = ['check_references', 'set_paused', 'check_restore', 'validate_confirmation',
           'catalog', 'purge_after', 'check_production', 'check_downstream', 'prepare_directory_restore']


def purge_after(retired_at: str) -> datetime:
    return datetime.fromisoformat(retired_at) + timedelta(days=7)


def validate_confirmation(request: dict) -> None:
    op = request['operation']
    if op == 'archive' and not request['include_snapshot']:
        raise ValueError('Compact archives require a new retirement ticket')
    if op not in ('retire', 'purge'):
        return
    if not isinstance(request.get('value'), str) or not 1 <= len(request['value'].strip()) <= 500:
        raise ValueError('A reason is required (1–500 characters)')
    count = request.get('count', 1)
    if type(count) is not int or not 1 <= count <= 500 or (op == 'purge' and count != 1):
        raise ValueError('Invalid confirmation count')
    expected = f"作废 {count} 个构建" if count > 1 else '作废 ' + request['name']
    if op == 'purge':
        expected = f"删除 {request['name']} {request['fingerprint'][-8:]}"
    if request.get('confirmation') != expected:
        raise ValueError('Confirmation does not match the selected build')


def set_paused(base: Path, fingerprint: str, paused: bool) -> None:
    path = real_tree(metadata_path(base, 'auto_update_pause.json'))
    if paused:
        atomic_json(path, {'build': fingerprint})
    else:
        path.unlink(missing_ok=True)


def check_restore(base: Path, fingerprint: str) -> None:
    from src.proj import PATH

    receipt = load(metadata_path(base, 'model_retirement.json'), {})
    if (receipt.get('build') == fingerprint or
            fingerprint in load(PATH.conf / 'model/retired_builds.json', {})):
        raise ValueError('Retired builds cannot be restored or reactivated')


def check_production(name: str) -> None:
    from src.res.model.runtime.lifecycle import ModelLifecycle

    if name in ModelLifecycle.production_names():
        raise ValueError(f'Production configuration references {name}')


def prepare_directory_restore(source: Path, target_name: str) -> None:
    """Apply the same retirement and pause rules to legacy directory restores."""
    fp = read_properties(metadata_path(source, 'property.jsonl')).get('build', {}).get('fingerprint')
    check_references(target_name, fp or '')
    if fp:
        check_restore(source, fp)
        set_paused(source, fp, True)


def _worklist():
    from src.proj import PATH
    from src.proj.env.schedules import schedule_stem
    from src.res.model.workflow.worklist_state import WorklistState

    names = set()
    builds = set()
    for file in PATH.sched_worklists.glob('*.yaml'):
        if file.name.startswith('.'):
            continue
        for ref, options in WorklistState.entries(PATH.read_yaml(file)).items():
            names.add(schedule_stem(ref))
            if options.get('resume_build'):
                builds.add(options['resume_build']['fingerprint'])
    return names, builds


def check_references(name: str, fingerprint: str = '') -> None:
    from src.res.model.runtime.core.basic import parse_model_input

    check_production(name)
    names, builds = _worklist()
    if parse_model_input(name)['model_clean_name'] in names or fingerprint in builds:
        raise ValueError(f'Active training worklist references {name}')


def _dependencies():
    from src.res.model.runtime.model_update_graph import collect_dependencies

    return collect_dependencies(all_models=True)['entries']


def _downstream(entries, name, fingerprint):
    return sorted({row['name'] for row in entries.values()
                   for kind, key, _ in row['references'] or ()
                   if key == (fingerprint if kind == 'build' else name)})


def check_downstream(name: str, fingerprint: str) -> None:
    entries = _dependencies()
    unknown = [row['name'] for row in entries.values() if row['unreadable'] and row['name'] != name]
    if unknown:
        raise ValueError('Cannot verify dependencies: ' + ', '.join(unknown[:10]))
    dependent = _downstream(entries, name, fingerprint)
    if dependent:
        raise ValueError('Active downstream models: ' + ', '.join(dependent[:10]))


def _usage(base: Path):
    total = snapshot = 0
    for root, _, files in os.walk(base):
        folder = Path(root)
        for filename in files:
            size = (folder / filename).lstat().st_size
            total += size
            if folder.is_relative_to(base / 'snapshot'):
                snapshot += size
    return dict(server_bytes=total, snapshot_bytes=snapshot)


def catalog(context, state: Path) -> dict:
    """Signed source inventory includes builds that have never received a ticket."""
    from src.res.model.runtime.core.basic import parse_model_input
    from src.res.model.runtime.core.model_path import source_models
    from src.res.model.runtime.lifecycle import ModelLifecycle
    from src.res.model.runtime.model_properties import has_completed_fit
    from src.res.model.runtime.model_update import automatic_model_policy, update_paused

    production = ModelLifecycle.production_names()
    names, pinned = _worklist()
    entries = _dependencies()
    available = {'name': {row['name'] for row in entries.values()},
                 'build': {row['build'] for row in entries.values() if row['build']}}
    rows = {}
    for model, base, stamp in source_models(context.model_root):
        if (base / '.build-preview-only').exists():
            continue
        properties = read_properties(metadata_path(base, 'property.jsonl'))
        fp = properties.get('build', {}).get('fingerprint')
        if not fp:
            continue
        name = model.full_name
        entry = entries.get(str(base.relative_to(context.model_root)), {})
        paused = update_paused(base, fp)
        try:
            check_restore(base, fp)
            invalid = False
        except ValueError:
            invalid = True
        if invalid or stamp:
            status = 'inactive'
        elif name in production:
            status = 'production'
        elif paused:
            status = 'paused'
        elif not automatic_model_policy(model):
            status = 'short' if model.is_short_test else 'excluded'
        elif (not entry or entry['unreadable'] or
              any(key not in available[kind] for kind, key, _ in entry['references'] or ())):
            status = 'blocked'
        elif not has_completed_fit(properties):
            status = 'unfinished'
        else:
            status = 'enabled'
        rows[fp] = dict(server_name=name, server_archived=bool(stamp), invalid=invalid,
                        auto_status=status, paused=paused, production=name in production,
                        scheduled=model.model_clean_name in names or fp in pinned,
                        downstream=_downstream(entries, name, fp), **_usage(base))
    for path in state.glob('*.json'):
        record = load(path, {})
        if not record.get('archived') or record.get('deleted'):
            continue
        name = record['name']
        package = real_tree(record['package'])
        rows[path.stem] = dict(server_name=name, server_archived=True, auto_status='inactive',
                               scheduled=parse_model_input(name)['model_clean_name'] in names or path.stem in pinned,
                               server_bytes=package.stat().st_size, production=name in production,
                               downstream=_downstream(entries, name, path.stem),
                               retired_at=record.get('retired_at'), snapshot_bytes=record.get('snapshot_bytes'))
    return rows
