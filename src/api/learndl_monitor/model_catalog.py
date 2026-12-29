"""Derive model attributes and configuration versions from the file catalog."""
from __future__ import annotations
from collections import defaultdict
from contextlib import suppress
from datetime import datetime
from html import unescape
from pathlib import PurePosixPath
import re

from src.ops.artifact_exchange.model_metadata import read_inventory
from src.shared.file_ops import real_tree
from src.shared.model_provenance import PROPERTY_FILE, read_properties

__all__ = ['describe_models', 'describe_html_logs', 'html_log_run', 'HTML_LOG', 'HTML_TITLE', 'PHASE_LOGS', 'versions']

HTML_LOG = re.compile(r'([0-9a-f]{32})(?:\.legacy-[0-9a-f]{64})?\.html')
HTML_TITLE = re.compile(r'<title\b[^>]*>(.*?)</title>', re.IGNORECASE | re.DOTALL)
PHASE_LOGS = {f'{folder}/{phase}.md': phase for folder in ('logs', 'run_logs') for phase in ('train', 'test')}


def html_log_run(relative):
    path = PurePosixPath(relative)
    if path.parent.as_posix() in ('logs/html', 'run_logs/html', 'html'):
        match = HTML_LOG.fullmatch(path.name)
        if match:
            return match[1]
    return ''


def _phase_runs(path, phase):
    runs = {}
    info = {}
    with real_tree(path).open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('## '):
                info = {}
                parts = line[3:].strip().split(' · ')
                if len(parts) != 4 or not re.fullmatch(r'[0-9a-f]{32}', parts[3]):
                    continue
                at, operation, _, run = parts
                try:
                    started = datetime.fromisoformat(at)
                except ValueError:
                    continue
                if started.tzinfo is None:
                    continue
                info = {'started': started, 'resume': operation == 'resume_train', 'status': ''}
                runs[run] = info
            elif info:
                if phase == 'train' and line.startswith('- In Stage [fit],') and 'resuming ' in line:
                    info['resume'] = True
                if line.rstrip() == f'- {phase} completed':
                    info['status'] = 'completed'
                elif line.startswith(f'- {phase} failed ('):
                    info['status'] = 'paused' if line.startswith(f'- {phase} failed (TrainingPaused)') else 'failed'
    return runs


def describe_html_logs(rows):
    """Label captures from the matching phase headers, including earlier runs in the same delivery."""
    captures, phase_logs = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get('trashed') or not row.get('model_root'):
            continue
        relative = row.get('relative', '')
        if run := html_log_run(relative):
            captures[row['model_root']].append((row, run))
        elif phase := PHASE_LOGS.get(relative):
            phase_logs[row['model_root']].append((phase, row['path']))

    result = {}
    for root, files in captures.items():
        runs = defaultdict(dict)
        for phase, path in phase_logs[root]:
            with suppress(OSError, ValueError):
                for run, info in _phase_runs(path, phase).items():
                    runs[run][phase] = info
        training = sorted((run for run in runs if 'train' in runs[run]),
                          key=lambda run: (runs[run]['train']['started'], run))
        segments = {run: i for i, run in enumerate(training, 1)}
        for row, run in files:
            phases = runs.get(run)
            if not phases:
                title = ''
                with suppress(OSError, ValueError):
                    with real_tree(row['path']).open(encoding='utf-8', errors='replace') as stream:
                        match = HTML_TITLE.search(stream.read(8192))
                    if match:
                        title = ' '.join(unescape(match[1]).split())[:160]
                result[row['id']] = {'title': title, 'short_id': run[:8]}
                continue
            train = phases.get('train', {})
            statuses = {info['status'] for info in phases.values()}
            status = next((key for key in ('failed', 'paused') if key in statuses), '')
            if statuses == {'completed'}:
                status = 'completed'
            result[row['id']] = {'training': bool(train), 'resume': train.get('resume', False),
                                 'testing': 'test' in phases, 'segment': segments.get(run),
                                 'started_at': min(info['started'] for info in phases.values()).isoformat(),
                                 'status': status}
    return result


def versions(rows):
    batches = defaultdict(list)
    local = {}
    for row in rows:
        name = row.get('relative', '')
        if row['type'] == 'metadata_index' or name.startswith(('configs/', 'logs/', 'metadata/')):
            if row.get('batch'):
                batches[row['batch']].append(row)
            else:
                local[name] = row

    if local:
        yield {'batch': '', 'files': [r['id'] for r in local.values()]}, local

    found = {}
    for batch, items in sorted(batches.items()):
        index = next((r for r in items if r['type'] == 'metadata_index'), None)
        members = [r for r in items if r is not index]
        for row in members:
            found[row['relative'], row['sha']] = row
        if index:
            try:
                inventory = read_inventory(index['path'])
                current = {name: found[name, sha] for name, sha in inventory.items() if (name, sha) in found}
                missing = len(inventory) - len(current)
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        else:
            current = {r['relative']: r for r in members}
            missing = 0
        yield {'batch': batch, 'historical': items[0].get('historical', False),
               'files': [r['id'] for r in current.values()], 'missing': missing}, current


def _describe_builds(rows, identifier):
    from src.res.model.lifecycle.manager import ModelLifecycle
    registered = ModelLifecycle.production_names()
    groups = defaultdict(list)
    for row in rows:
        if row.get('model') and not row.get('trashed'):
            groups[identifier(row)].append(row)
    models = {}
    for key, files in groups.items():
        row = files[0]
        model, host = row['model'], row['host']
        short = model.startswith('st@')
        parts = model.removeprefix('st@').split('@')
        properties, stage = {}, None
        available = list(versions(files))
        if available:
            _, latest = available[-1]
            if prop := latest.get('metadata/property.jsonl') or latest.get(PROPERTY_FILE):
                with suppress(OSError, ValueError, TypeError, KeyError):
                    properties = read_properties(prop['path'])
            if lifecycle := latest.get('metadata/lifecycle.yaml') or latest.get('configs/lifecycle.yaml'):
                from yaml import safe_load, YAMLError

                with suppress(OSError, ValueError, TypeError, AttributeError, YAMLError):
                    value = safe_load(lifecycle['path'].read_text()).get('stage')
                    if value in ('exploration', 'validation', 'production'):
                        stage = value
        stage = ModelLifecycle.catalog_stage(row.get('display_name', model), stage, registered,
                                             archived=row.get('physically_archived', False))
        initial = properties.get('initial_training', {})
        training = [p for p in (initial, initial.get('latest_full_training', {}),
                                properties.get('resume_training', {}))
                    if p.get('finished_at') and p.get('status') in ('success', 'estimated')]
        models[key] = {
            'id': key, 'host': host, 'name': row.get('display_name', model), 'source_name': model,
            'physically_archived': row.get('physically_archived', False), 'archive_stamp': row.get('archive_stamp'),
            'server_archived': row.get('server_archived'),
            'module_type': parts[0] if parts[0] in ('nn', 'boost', 'factor', 'linear') else None,
            'module': parts[1] if len(parts) > 1 else None, 'short_test': short if len(parts) > 1 else None,
            'stage': stage, 'experiments': sorted({r['type'] for r in files} & {'tensorboard', 'optuna'}),
            'properties': properties, 'last_train': max(training, key=lambda p: p['finished_at'], default={}),
            'versions': [public for public, _ in reversed(available)],
        }
    return models


def describe_models(rows, identifier):
    by_build = _describe_builds(rows, lambda row: (identifier(row), row.get('build', '')))
    grouped = defaultdict(list)
    for (model_id, build), description in by_build.items():
        grouped[model_id].append(description | {'id': model_id, 'build': build})

    def order(description):
        prefix, _, suffix = description['build'].rpartition('.')
        return (prefix, int(suffix) if suffix.isdigit() else -1, description['build'])

    result = {}
    for model_id, builds in grouped.items():
        builds.sort(key=order, reverse=True)
        result[model_id] = builds[0] | {'builds': builds}
    return result
