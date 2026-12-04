"""Move model metadata and confirmed execution captures without rebuilding any model."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from shutil import copystat

from src.automation.artifact_exchange.archive_paths import update_state
from src.automation.artifact_exchange.core import Config, _file_lock, digest, locked, safe_path
from src.automation.artifact_exchange.model_builds import INDEX, PENDING, replace_file
from src.automation.artifact_exchange.model_metadata import canonical_member, received_capture_path
from src.proj import PATH, Logger
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_json, fsync_dir, real_tree
from src.shared.model_provenance import METADATA_PATHS, metadata_path

__all__ = ['apply', 'verify', 'inventory']

JOURNAL = 'migrations/model-layout-0.7.23.pending.json'
PLAN = 'model-layout.json'


def _read(path):
    return json.loads(real_tree(path).read_bytes())


def _folders(models, external):
    for family in ('nn', 'boost', 'factor', 'linear', 'st', 'archive'):
        for base in sorted(real_tree(models / family).glob('*')):
            if not base.name.startswith('.') and real_tree(base).is_dir():
                yield base, False
    for pattern in ('*/*/build*', 'archive/*/*/build*'):
        for base in sorted(real_tree(external).glob(pattern)):
            if any(part.startswith('.') for part in base.relative_to(external).parts) or not real_tree(base).is_dir():
                continue
            if real_tree(base / PENDING).exists():
                raise ValueError(f'Finish pending artifact delivery before migrating {base}')
            if not (base / INDEX).is_file() or _read(base / INDEX)['build']['name'] != base.name:
                raise ValueError(f'Missing or inconsistent build index: {base}')
            yield base, True


def _plan(base, external, trash):
    index = _read(base / INDEX) if external else {}
    files = index.get('files', {})
    names = set(METADATA_PATHS.values()) | set(files)
    for directory in ('html', 'run_logs/html', 'results'):
        names.update(p.relative_to(base).as_posix() for p in real_tree(base / directory).glob('*.html'))
    moves, unknown, reserved = [], [], {}
    names.update(p.relative_to(base).as_posix() for p in trash if p.is_relative_to(base))
    for name in sorted(names):
        source = real_tree(base / safe_path(name))
        record = files.get(name)
        evidence = source if source.is_file() else trash.get(source, source)
        if not source.is_file() and record is None and evidence == source:
            continue
        target = canonical_member(name, evidence)
        if target == name:
            if source.parent == base / 'results' and source.suffix == '.html':
                unknown.append(name)
            continue
        if evidence.is_file():
            sha = digest(evidence)
        elif record is not None:
            sha = record['sha256']
        else:
            raise FileNotFoundError(evidence)
        if record and (record['path'] != name or sha != record['sha256']):
            raise ValueError(f'File differs from build index: {source}')
        # Only a run-specific original filename establishes a run, since cumulative
        # packages (including backfills) can contain captures from earlier runs.
        if external and record and target.startswith('logs/html/'):
            target = received_capture_path(target, name)
        destination = real_tree(base / target)
        previous = reserved.get(target) or files.get(target, {}).get('sha256')
        if destination.exists():
            existing = digest(destination)
            if previous and existing != previous:
                raise ValueError(f'Inconsistent destination: {destination}')
            previous = existing
        if previous and previous != sha:
            if external and record and target.startswith('logs/html/'):
                raise ValueError(f'Conflicting indexed capture: {source} and {destination}')
            if destination.suffix != '.html':
                raise ValueError(f'Conflicting model metadata: {source} and {destination}')
            target = destination.with_name(f'{destination.stem}.legacy-{sha}.html').relative_to(base).as_posix()
            other = real_tree(base / target)
            if ((other.exists() and digest(other) != sha)
                    or files.get(target, {}).get('sha256', sha) != sha):
                raise ValueError(f'Conflicting historical capture: {other}')
        reserved[target] = sha
        moves.append(dict(old=name, new=target, sha=sha, present=source.is_file()))
    missing = [name for name in ('model_manifest.json', 'evaluation_manifest.json')
               if not metadata_path(base, name).is_file()]
    return dict(base=str(base), external=external, moves=moves, missing_manifests=missing, unclassified_html=unknown,
                index_sha=digest(base / INDEX) if external and moves else None)


def inventory(models, config, monitor):
    """Read-only preflight. Record ambiguous HTML and physical paths before modifying any build."""
    trash = {Path(_read(path)['original']): real_tree(path.parent / 'payload')
             for path in monitor.glob('*/trash/*/item.json')}
    return [_plan(base, external, trash) for base, external in _folders(models, config.results / 'external/models')]


def _new_index(index, moves):
    files = index['files']
    for move in moves:
        old, new = move['old'], move['new']
        if old not in files:
            continue
        row = files.pop(old)
        existing = files.get(new)
        if existing and existing['sha256'] != row['sha256']:
            raise ValueError(f'Conflicting indexed model files: {old}, {new}')
        if not existing or (row['sequence'], row['stamp']) >= (existing['sequence'], existing['stamp']):
            files[new] = row | {'path': new}
        if old.endswith('.html'):
            index.setdefault('layout_aliases', {})[old] = new
    return index


def _save_original(source, backup, expected):
    if not backup.exists():
        if not source.is_file() or digest(source) != expected:
            raise ValueError(f'Model file changed since preflight: {source}')
        replace_file(source, backup)
        copystat(source, backup)
    if digest(backup) != expected:
        raise ValueError(f'Model backup checksum mismatch: {backup}')


def _apply_one(entry, backup, mapping):
    base = real_tree(entry['base'])
    moves = entry['moves']
    for move in moves:
        src = real_tree(base / safe_path(move['old']))
        dst = real_tree(base / safe_path(move['new']))
        mapping[src] = dst
        if not move['present']:
            continue
        saved = backup / move['old']
        _save_original(src, saved, move['sha'])
        if dst.exists():
            if digest(dst) != move['sha']:
                raise ValueError(f'Model destination differs: {dst}')
        else:
            replace_file(saved, dst)
            copystat(saved, dst)
    if entry['index_sha']:
        path = base / INDEX
        _save_original(path, backup / INDEX, entry['index_sha'])
        expected = _new_index(_read(backup / INDEX), moves)
        if _read(path) != expected:
            if digest(path) != entry['index_sha']:
                raise ValueError(f'Build received another update after preflight: {path}')
            atomic_json(path, expected)
    for move in moves:
        old = real_tree(base / safe_path(move['old']))
        if old.exists():
            if not move['present'] or digest(old) != move['sha']:
                raise ValueError(f'Model source changed during migration: {old}')
            old.unlink()
            fsync_dir(old.parent)
    parents = {p.as_posix() for move in moves for p in Path(move['old']).parents}
    for relative in ('html', 'run_logs/html', 'run_logs'):
        if relative not in parents:
            continue
        folder = real_tree(base / relative)
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


def _backup_for(root, entry):
    return root / sha256(entry['base'].encode()).hexdigest()


def apply(ctx):
    config = Config.load()
    monitor = ctx.root / PATH.local.relative_to(PATH.main) / 'learndl_monitor'
    pending = config.state / JOURNAL
    with ExitStack() as locks:
        locks.enter_context(locked(config, 'receive'))
        for area in ('model_preview', 'experiments'):
            if (monitor / area).is_dir():
                locks.enter_context(_file_lock(monitor / area / 'operations.lock'))
        if pending.exists():
            plan = real_tree(_read(pending)['plan'])
        else:
            entries = inventory(PATH.model, config, monitor)
            plan = ctx.backup_dir / PLAN
            atomic_json(plan, entries)
            atomic_json(pending, {'plan': str(plan)})
        atomic_json(ctx.backup_dir / 'plan-location.json', {'plan': str(plan)})
        mapping = {}
        for entry in _read(plan):
            if not entry['moves']:
                continue
            base = real_tree(entry['base'])
            if not base.is_dir():
                raise FileNotFoundError(base)
            backup = _backup_for(plan.parent, entry)
            if entry['external']:
                _apply_one(entry, backup, mapping)
            else:
                with ModelLifecycle(base).lock():
                    _apply_one(entry, backup, mapping)
        if mapping:
            update_state(config, monitor, mapping, backup_dir=plan.parent / 'references')
        Logger.stdout(f'Organized {len(mapping)} model paths. Inventory and backups: {plan}', vb_level=0)


def verify(ctx):
    config = Config.load()
    plan = real_tree(_read(ctx.backup_dir / 'plan-location.json')['plan'])
    with locked(config, 'receive'):
        for entry in _read(plan):
            base = real_tree(entry['base'])
            for move in entry['moves']:
                dst = real_tree(base / safe_path(move['new']))
                if real_tree(base / safe_path(move['old'])).exists():
                    return False
                if move['present'] and (not dst.is_file() or digest(dst) != move['sha']):
                    return False
            if entry['index_sha']:
                original = _read(_backup_for(plan.parent, entry) / INDEX)
                if _read(base / INDEX) != _new_index(original, entry['moves']):
                    return False
        pending = config.state / JOURNAL
        if pending.exists():
            if _read(pending)['plan'] != str(plan):
                return False
            pending.unlink()
            fsync_dir(pending.parent)
    return True

if __name__ == '__main__':
    preview = inventory(PATH.model, Config.load(), PATH.local / 'learndl_monitor')
    Logger.stdout(json.dumps(preview, ensure_ascii=False, indent=2), vb_level=0)
