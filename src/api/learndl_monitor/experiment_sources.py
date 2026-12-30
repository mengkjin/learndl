"""Discover local and synchronized TensorBoard and Optuna sources for the console."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

__all__ = ['synced_sources', 'source_groups']


def synced_sources(results, *, timestamps=False):
    """List experiment ZIPs from committed batches and model build indexes."""
    from src.shared.artifact_config import Config
    from src.ops.artifact_exchange.core import archived_batches, experiment_members, received_member
    from src.shared.file_ops import real_tree
    result = {'tensorboard': [], 'optuna': []}
    seen = set()
    results = results.resolve()
    config = Config(results=results)
    if not results.exists():
        return result
    for folder, manifest in archived_batches(config):
        if manifest['schema_version'] != 2:
            continue
        try:
            members = experiment_members(manifest)
            stamp = manifest.get('created_at', '')
            date = datetime.strptime(stamp, '%Y%m%dT%H%M%S%fZ').strftime('%Y-%m-%d %H:%M:%S UTC')
            label = ' · '.join([manifest['host'], manifest['category'], manifest['experiment'], date, manifest['status']])
            for name, kind in members.items():
                path = real_tree(folder / received_member(manifest, name, members, folder=folder))
                if path.is_file() and str(path) not in seen:
                    seen.add(str(path))
                    result[kind].append({'path': str(path), 'label': label + ' · ' + name, '_stamp': stamp})
        except (ValueError, KeyError, TypeError, OSError):
            continue
    from src.ops.artifact_exchange.model_builds import archived_builds

    for folder, index in archived_builds(config):
        for row in index['files'].values():
            kind = row['kind']
            if kind not in result:
                continue
            try:
                path = real_tree(folder / row['path'])
                stamp = row['stamp']
                if not re.fullmatch(r'[0-9]{8}T[0-9]{12}Z', stamp):
                    stamp = '19700101T000000000000Z'  # Migrated protocol v1 batch ID.
                datetime.strptime(stamp, '%Y%m%dT%H%M%S%fZ')
                if path.is_file() and str(path) not in seen:
                    seen.add(str(path))
                    label = ' · '.join([index['host'], index['model'], folder.name, row['path']])
                    result[kind].append({'path': str(path), 'label': label, '_stamp': stamp})
            except (ValueError, OSError):
                continue
    for items in result.values():
        items.sort(key=lambda item: (item['_stamp'], item['path']), reverse=True)
        for item in items:
            stamp = item.pop('_stamp')
            if timestamps:
                item['_timestamp'] = datetime.strptime(stamp, '%Y%m%dT%H%M%S%fZ').replace(tzinfo=timezone.utc).timestamp()
    return result


def source_groups():
    from src.proj import PATH
    from src.api.pkgs.dashboard import archived_tensorboard_index, tensorboard_snapshot_ready, model_tensorboard, saved_optuna_databases

    def option(path, label):
        return {'path': str(path), 'label': label}

    bases = {p.parent.parent for pattern in ('*/*/results/tensorboard', '*/*/snapshot/tensorboard', '*/results/tensorboard', '*/snapshot/tensorboard')
             for p in PATH.model.glob(pattern) if not p.is_relative_to(PATH.model_archive)}
    trained = [p for base in bases if tensorboard_snapshot_ready(p := model_tensorboard(base))]
    def trained_time(path):
        stamps = []
        for event in path.rglob('*tfevents*'):
            try:
                match = re.search(r'\.tfevents\.(\d+)(?:\.|$)', event.name)
                stamp = int(match.group(1)) if match else event.stat().st_mtime
                datetime.fromtimestamp(stamp)
                stamps.append(stamp)
            except (OSError, ValueError, OverflowError):
                continue
        return max(stamps) if stamps else path.stat().st_mtime

    dated = sorted(((trained_time(p), p) for p in trained), key=lambda item: (-item[0], str(item[1])))
    recent = [option(p, f'{datetime.fromtimestamp(stamp).astimezone():%Y-%m-%d %H:%M:%S %Z} · {p.parent.parent.relative_to(PATH.model)}')
              for stamp, p in dated]
    archived = archived_tensorboard_index(PATH.model_archive)
    databases = sorted(saved_optuna_databases(PATH), key=lambda p: p.stat().st_mtime, reverse=True)
    def optuna_label(path):
        return str(path.relative_to(PATH.optuna) if path.is_relative_to(PATH.optuna)
                   else path.relative_to(PATH.model))

    from src.shared.artifact_config import Config
    from src.ops.artifact_exchange.core import archived_batches, experiment_members
    from src.shared.file_ops import real_tree
    config = Config.load()
    synchronized = synced_sources(config.results, timestamps=True)

    def latest(kind, local):
        candidates = local + [(item['_timestamp'], option(item['path'], item['label']))
                              for item in synchronized[kind]]
        selected, seen = [], set()
        for _, item in sorted(candidates, key=lambda entry: (-entry[0], entry[1]['path'])):
            canonical = str(Path(item['path']).resolve())
            if canonical not in seen:
                selected.append(item)
                seen.add(canonical)
            if len(selected) == 3:
                break
        return selected

    recent = latest('tensorboard', [(stamp, item) for (stamp, _), item in zip(dated, recent)])
    recent_optuna = latest('optuna', [(p.stat().st_mtime, option(
        p, f'{datetime.fromtimestamp(p.stat().st_mtime).astimezone():%Y-%m-%d %H:%M:%S %Z} · {optuna_label(p)}'))
        for p in databases])
    def synced(kind):
        return {'zh': '同步研究实验', 'en': 'Synchronized research experiments', 'items': [option(item['path'], item['label']) for item in synchronized[kind]]}

    def legacy_label(path, folder):
        host = '来源未知'
        try:
            manifest = json.loads((path.parent / 'source.json').read_text())
            if isinstance(manifest.get('host'), str) and manifest['host']:
                host = manifest['host']
        except (ValueError, OSError, AttributeError):
            pass
        return host + ' · ' + str(path.relative_to(folder))

    def downloaded(kind):
        folder = config.results / 'custom/legacy/model_experiments' / kind
        packages = sorted((p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() == '.zip'),
                          key=lambda p: (-p.stat().st_mtime, str(p)))
        received = []
        for batch, manifest in archived_batches(config):
            if manifest['schema_version'] == 1 and manifest['kind'] == kind:
                for name in experiment_members(manifest):
                    path = real_tree(batch / name)
                    if path.is_file():
                        received.append(option(path, legacy_label(path, batch)))
        return {'zh': '下载的实验压缩包', 'en': 'Downloaded experiment ZIPs',
                'items': [option(p, legacy_label(p, folder)) for p in packages] + received}
    groups = {
        'tensorboard': [
            {'zh': '最近训练', 'en': 'Latest training', 'items': recent},
            {'zh': '已训练模型', 'en': 'Trained models', 'items': [option(p, str(p.parent.parent.relative_to(PATH.model))) for p in sorted(trained)]},
            {'zh': '归档模型', 'en': 'Archived models', 'items': [option(model_tensorboard(p), f'{module} / {name} / {p.name}')
                for module, names in archived.items() for name, paths in names.items() for p in paths]},
            synced('tensorboard'),
            downloaded('tensorboard'),
        ],
        'optuna': [
            {'zh': '最近实验', 'en': 'Latest study', 'items': recent_optuna},
            {'zh': '已保存实验', 'en': 'Saved studies', 'items': [option(p, optuna_label(p)) for p in databases]},
            synced('optuna'),
            downloaded('optuna'),
        ],
    }

    for sections in groups.values():
        seen = set()
        for section in sections:
            if section['en'] not in ('Synchronized research experiments', 'Downloaded experiment ZIPs'):
                continue
            items = []
            for item in section['items']:
                canonical = str(Path(item['path']).resolve())
                if canonical not in seen:
                    items.append(item)
                    seen.add(canonical)
            section['items'] = items
    return groups
