"""Backfill epoch workbooks on the source and receiver using existing build identities."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
import re
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from src.automation.artifact_exchange.core import ArtifactSpec, Config, digest, locked, publish_artifacts, sandboxed, send_prepared
from src.automation.artifact_exchange.model_builds import INDEX, METRICS_BACKFILL_TASK, PENDING, archived_builds, load
from src.proj import Logger, PATH
from src.res.model.util.core.model_path import source_models
from src.res.model.util.lifecycle import ModelLifecycle
from src.res.model.util.metric.workbooks import DATASETS, EPOCH_KEYS, epoch_sheet, legacy_batch_steps, with_batch_steps, write_summary
from src.res.model.util.model_identity import build_identity
from src.shared.file_ops import atomic_bytes, atomic_json, fsync_dir, real_tree

__all__ = ['apply', 'verify']

TASK = METRICS_BACKFILL_TASK
REPORT = 'training-metrics.json'
OLD_FULL = 'snapshot/metrics'
FULL = 'snapshot/metrics_full'


def _existing(base: Path, relative: str) -> list[Path]:
    return [real_tree(path) for path in sorted(real_tree(base / relative).glob('model.*.xlsx'))
            if re.fullmatch(r'model\.\d+\.\d{8}\.xlsx', path.name)]


def _move_full(base: Path) -> None:
    old = real_tree(base / OLD_FULL)
    if not old.exists():
        return
    new = real_tree(base / FULL)
    if not old.is_dir() or (new.exists() and not new.is_dir()):
        raise ValueError(f'Expected metrics directories: {old}, {new}')
    if not new.exists():
        old.rename(new)
        fsync_dir(new.parent)
        return

    entries = [(real_tree(path), real_tree(new / path.name)) for path in sorted(old.iterdir())]
    for source, target in entries:
        if target.exists() and (not source.is_file() or not target.is_file() or digest(source) != digest(target)):
            raise ValueError(f'Conflicting full metrics: {source}, {target}')
    for source, target in entries:
        if target.exists():
            source.unlink()  # Verified byte-for-byte duplicate.
        else:
            source.rename(target)
    fsync_dir(new)
    fsync_dir(old)
    old.rmdir()
    fsync_dir(new.parent)


def _move_index_entries(files: Mapping[str, dict]) -> dict[str, dict]:
    updated = dict(files)
    for name, record in files.items():
        if not name.startswith(OLD_FULL + '/'):
            continue
        target = FULL + name[len(OLD_FULL):]
        if target in files and files[target]['sha256'] != record['sha256']:
            raise ValueError(f'Conflicting full metrics index entries: {name}, {target}')
        updated.setdefault(target, record | {'path': target})
        updated.pop(name)
    return updated


def _convert(source: Path, target: Path) -> None:
    try:
        with pd.ExcelFile(source, engine='openpyxl') as book:
            sheets = [name for name in book.sheet_names if isinstance(name, str) and epoch_sheet(name)]
            if not sheets:
                raise ValueError('No epoch sheets')
            counts = {dataset: legacy_batch_steps(book, dataset) for dataset in DATASETS
                      if any(name.startswith(f'{dataset}_') for name in sheets)}
            tables = {}
            for name in sheets:
                frame = pd.read_excel(book, name).drop(columns='Unnamed: 0', errors='ignore')
                tables[name] = with_batch_steps(frame, counts[name.split('_', 1)[0]])
                _validate_epoch(tables[name], source, name)
            if 'submodel_attempts' in book.sheet_names:
                tables['submodel_attempts'] = pd.read_excel(book, 'submodel_attempts').drop(columns='Unnamed: 0', errors='ignore')
        write_summary(target, tables)
    except Exception as exc:
        raise ValueError(f'Cannot summarize {source}: {exc}') from exc


def _validate_epoch(frame, path, sheet):
    steps = pd.to_numeric(frame['batch_steps'], errors='coerce')
    if (frame.empty or frame[EPOCH_KEYS].isna().any().any() or frame.duplicated(EPOCH_KEYS).any()
            or not ((steps >= 1) & (steps % 1 == 0)).all()):
        raise ValueError(f'Invalid epoch keys or batch counts in {path}: {sheet}')


def _validate_summary(path: Path) -> None:
    """Check archived previews even when the original batch rows are unavailable."""
    try:
        with pd.ExcelFile(path, engine='openpyxl') as book:
            sheets = [str(name) for name in book.sheet_names if name != 'submodel_attempts']
            if not sheets or not all(epoch_sheet(name) for name in sheets):
                raise ValueError(f'Invalid epoch summary sheets: {path}')
            for name in sheets:
                _validate_epoch(pd.read_excel(book, name), path, name)
    except (BadZipFile, KeyError, OSError) as exc:
        raise ValueError(f'Invalid summary workbook {path}: {exc}') from exc


def _receipt(config, target):
    key = hashlib.sha256(str(target).encode()).hexdigest()
    return config.state / 'migrations/0.7.28-001/workbooks' / f'{key}.json'


def _ensure_summary(config, source, target):
    receipt = _receipt(config, target)
    source_sha = digest(source)
    if target.is_file() and load(receipt) == {'source': source_sha, 'summary': digest(target)}:
        return False
    _convert(source, target)
    _validate_summary(target)
    atomic_json(receipt, {'source': source_sha, 'summary': digest(target)})
    return True


def _publish(config, base, model, summaries):
    build = build_identity(base)
    files = {path.name: digest(path) for path in summaries}
    run = '0.7.28-' + hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest()
    spec = ArtifactSpec(base / 'results/metrics', category='model_training', experiment=model,
                        destination='results/metrics', members=tuple(files))
    record, = publish_artifacts(TASK, run, [spec], config=config, build=build, prepare_only=True)
    if record['status'] in ('published', 'skipped'):
        return record['status']
    if record['status'] == 'prepared':
        outcome, = send_prepared([record.copy()], config)
        if outcome['status'] == 'published':
            return 'published'
        spool = config.state / 'outbox' / record['outbox_key'] / 'package.zip'
        if spool.is_file() and digest(spool) == record['sha256']:
            return 'pending'
    raise ValueError(f'Could not stage metrics delivery for {model}: {record}')


def _external(config, backup):
    """Index locally derived results when an archived build actually contains legacy metrics."""
    count = 0
    with locked(config, 'receive'):
        for base, index in archived_builds(config, pending=True):
            files = index['files']
            renamed = _move_index_entries(files)
            if (not (base / OLD_FULL).exists() and renamed == files and not _existing(base, FULL)):
                continue
            if (base / PENDING).exists():
                raise ValueError(f'Finish the pending artifact delivery for {base}')
            _move_full(base)
            new = {}
            for source in _existing(base, FULL):
                relative = f'results/metrics/{source.name}'
                target = real_tree(base / relative)
                record = files.get(relative)
                if record and not target.exists():
                    continue  # Respect receiver-side deletions.
                previous = renamed.get(source.relative_to(base).as_posix(), {})
                if previous and digest(source) != previous['sha256']:
                    raise ValueError(f'Full workbook differs from the build index: {source}')
                if record and record['package'] != TASK:
                    if digest(target) != record['sha256']:
                        raise ValueError(f'Received summary differs from the build index: {target}')
                    _validate_summary(target)
                    continue
                _ensure_summary(config, source, target)
                new[relative] = dict(path=relative, sha256=digest(target), size=target.stat().st_size,
                                     kind='reports', stamp='', sequence=0,
                                     package=TASK, run=previous.get('run', ''))
            if renamed | new != files:
                saved = backup / base.relative_to(config.results) / INDEX
                if not saved.exists():
                    atomic_bytes(saved, real_tree(base / INDEX).read_bytes())
                atomic_json(base / INDEX, index | {'files': renamed | new})
                count += len(new)
    return count


def apply(ctx):
    config = Config.load()
    deliveries = []
    generated = 0
    for model, base, _ in source_models(PATH.model):
        if not (base / OLD_FULL).exists() and not _existing(base, FULL) and not _existing(base, 'results/metrics'):
            continue
        with ModelLifecycle(base).lock():
            _move_full(base)
            for source in _existing(base, FULL):
                target = real_tree(base / 'results/metrics' / source.name)
                generated += int(_ensure_summary(config, source, target))
            summaries = _existing(base, 'results/metrics')
            for path in summaries:
                if not (base / FULL / path.name).is_file():
                    _validate_summary(path)
            if summaries and config.enabled and config.role == 'publisher' and not sandboxed():
                status = _publish(config, base, model.full_name, summaries)
                deliveries.append(dict(model=model.full_name, base=str(base), status=status))
        Logger.stdout(f'Training metrics: {base.name}: {len(summaries)} summaries', vb_level=0)
    indexed = _external(config, ctx.backup_dir) if (config.results / 'external/models').is_dir() else 0
    atomic_json(ctx.backup_dir / REPORT, dict(generated=generated, indexed=indexed, deliveries=deliveries))


def verify(ctx):
    if not (ctx.backup_dir / REPORT).is_file():
        return False
    config = Config.load()
    for _, base, _ in source_models(PATH.model):
        if (base / OLD_FULL).exists():
            return False
        for path in _existing(base, FULL):
            target = real_tree(base / 'results/metrics' / path.name)
            if not target.is_file() or load(_receipt(config, target)) != {'source': digest(path), 'summary': digest(target)}:
                return False
        for target in _existing(base, 'results/metrics'):
            if not (base / FULL / target.name).is_file():
                _validate_summary(target)
    for base, index in archived_builds(config, pending=True):
        if (base / OLD_FULL).exists() or any(name.startswith(OLD_FULL + '/') for name in index['files']):
            return False
        for path in _existing(base, FULL):
            relative = f'results/metrics/{path.name}'
            record = index['files'].get(relative)
            if not record:
                return False
            target = real_tree(base / relative)
            if target.is_file():
                sha = digest(target)
                if sha != record['sha256'] or (record['package'] == TASK and
                        load(_receipt(config, target)) != {'source': digest(path), 'summary': sha}):
                    return False
    return True
