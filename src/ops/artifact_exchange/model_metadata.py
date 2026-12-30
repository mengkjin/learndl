"""Publication of model configuration and diagnostic files alongside results."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import re
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

from src.shared.model_provenance import METADATA_PATHS

from .core import ArtifactSpec
from src.shared.file_ops import atomic_json, file_sha256 as digest, real_tree
from .share import component

__all__ = [
    'DIRECTORIES',
    'canonical_member',
    'received_capture_path',
    'INVENTORY',
    'BACKFILL_TASK',
    'metadata_files',
    'migrate_model_html',
    'read_inventory',
    'metadata_baseline',
    'metadata_specs',
]

DIRECTORIES = {
    'configs': {'.yaml', '.yml', '.json', '.toml'},
    'metadata': {'.json', '.jsonl', '.yaml'},
    'logs': {'.log', '.txt', '.json', '.jsonl', '.md', '.html', '.yaml', '.yml'},
}
INVENTORY = '.model-metadata/inventory.json'
BACKFILL_TASK = 'model_metadata_backfill'


def canonical_member(relative: str, source: Path) -> str:
    """Classify historical members without treating arbitrary research HTML as execution logs."""
    path = Path(relative)
    if METADATA_PATHS.get(path.name) == relative:
        return f'metadata/{path.name}'
    if path.suffix != '.html':
        return relative
    if path.parent.as_posix() in ('html', 'run_logs/html'):
        return f'logs/html/{path.name}'
    if path.parent.as_posix() == 'results' and source.is_file():
        if re.fullmatch(r'(?:.*_)?(?:training|testing|fitting|fitting_testing|unknown)(?:_output)?\.html', path.name):
            with source.open('rb') as stream:
                header = stream.read(131072)
            if b'<div class="add-infos' in header and b'<title>' in header:
                return f'logs/html/{path.name}'
    return relative


def received_capture_path(canonical: str, wire: str) -> str:
    """Reserve the canonical name for modern packets and a stable slot for each legacy wire path."""
    path = Path(canonical)
    return path.with_name(f'{path.stem}.legacy-{sha256(wire.encode()).hexdigest()}.html').as_posix()


def migrate_model_html(base, *, backup_dir=None):
    """Move legacy source captures under logs; callers hold the model lifecycle lock."""
    old = real_tree(base / 'run_logs/html')
    if not old.is_dir():
        return
    target = real_tree(base / 'logs/html')
    for source in sorted(old.glob('*.html')):
        source = real_tree(source)
        if not source.is_file():
            continue
        if backup_dir is not None:
            backup = real_tree(backup_dir / source.name)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, backup)
        target.mkdir(parents=True, exist_ok=True)
        destination = real_tree(target / source.name)
        if destination.exists() and digest(destination) != digest(source):
            destination = real_tree(target / f'{source.stem}.legacy-{digest(source)}.html')
        if destination.exists():
            if digest(destination) != digest(source):
                raise ValueError(f'Conflicting legacy HTML: {destination}')
            source.unlink()
        else:
            source.rename(destination)
    for folder in (old, old.parent):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


def metadata_files(base):
    for directory, suffixes in DIRECTORIES.items():
        folder = base / directory
        if not folder.exists():
            continue
        for path in sorted(real_tree(folder).rglob('*')):
            relative = path.relative_to(base)
            if directory == 'metadata' and (len(relative.parts) != 2 or path.name not in METADATA_PATHS):
                continue
            if (not any(part.startswith('.') for part in relative.parts)
                    and path.suffix.lower() in suffixes and not path.is_symlink() and path.is_file()):
                yield real_tree(path), relative.as_posix()


def read_inventory(path):
    try:
        return json.loads(real_tree(path).read_text())
    except FileNotFoundError:
        return {}


def metadata_baseline(config, model):
    return real_tree(config.state / 'model_metadata' / component(config.source_host) / (component(model) + '.json'))


@contextmanager
def metadata_specs(config, base, model, *, full=False):
    """Describe a complete inventory, with bytes for members changed since the prior snapshot."""
    current = {relative: digest(path) for path, relative in metadata_files(base)}
    baseline = metadata_baseline(config, model)
    previous = {} if full else read_inventory(baseline)
    specs = []
    if current == previous:
        yield specs, baseline, current
        return
    for directory in DIRECTORIES:
        members = tuple(name.split('/', 1)[1] for name, sha in current.items()
                        if name.startswith(directory + '/') and previous.get(name) != sha)
        if members:
            specs.append(ArtifactSpec(base / directory, category='model_training', members=members, destination=directory))
    with TemporaryDirectory(prefix='learndl-model-metadata-') as temp:
        index = Path(temp).resolve() / 'inventory.json'
        atomic_json(index, current)
        specs.append(ArtifactSpec(index, category='model_training', destination='.model-metadata'))
        yield specs, baseline, current
