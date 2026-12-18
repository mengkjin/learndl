"""Read saved model configurations and checkpoint metadata for the model inventory."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import suppress
from functools import lru_cache
from itertools import islice
import math
from pathlib import Path
import re

from yaml import YAMLError, safe_load

from src.shared.file_ops import real_tree
from src.shared.model_manifest import ModelManifest
from src.shared.model_provenance import metadata_path

__all__ = ['model_details', 'saved_model_config']

_MAX_CONFIG = 512 * 1024
_DATE = re.compile(r'[0-9]{8}')
_NODE = re.compile(r'[0-9]+:([0-9]{8}):[^:]+')


@lru_cache(maxsize=1024)
def _config_at(path: Path, stamp: tuple[int, int, int, int]) -> dict | None:
    with path.open('rb') as source:
        content = source.read(_MAX_CONFIG + 1)
    if len(content) > _MAX_CONFIG:
        return None
    value = safe_load(content)
    return value if isinstance(value, dict) else None


def _stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size


def _config(path: Path) -> dict | None:
    try:
        path = real_tree(path)
        return _config_at(path, _stamp(path))
    except (OSError, ValueError, RecursionError, YAMLError):
        return None


def _value(config: Mapping, key: str):
    if key in config:
        return config[key]
    current = config
    for part in key.split('.'):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _input_items(value) -> list[str]:
    seen: set[int] = set()

    def walk(item, depth: int) -> Iterator[str]:
        if isinstance(item, str):
            yield from (part.strip() for part in item.split('+') if part.strip())
        elif isinstance(item, (list, dict)) and depth < 16 and id(item) not in seen:
            seen.add(id(item))
            for child in item.values() if isinstance(item, dict) else item:
                yield from walk(child, depth + 1)

    return list(islice(walk(value, 0), 128))


@lru_cache(maxsize=1024)
def _manifest_dates(path: Path, stamp: tuple[int, int, int, int]) -> int:
    return len({match[1] for key in ModelManifest.read(path).nodes if (match := _NODE.fullmatch(key))})


def _date_count(base: Path) -> int | None:
    with suppress(OSError, ValueError, TypeError):
        manifest = real_tree(metadata_path(base, 'model_manifest.json'))
        count = _manifest_dates(manifest, _stamp(manifest))
        if count:
            return count
    with suppress(OSError, ValueError):
        archive = real_tree(base / 'archive')
        if archive.is_dir():
            dates = {day.name for member in archive.iterdir()
                     if member.name.isdecimal() and not member.is_symlink() and member.is_dir()
                     for day in member.iterdir()
                     if _DATE.fullmatch(day.name) and not day.is_symlink() and day.is_dir()}
            return len(dates)
    return None


def _algo_path(base: Path, module: object) -> Path | None:
    if isinstance(module, str) and re.fullmatch(r'[\w-]+', module):
        return base / 'configs' / f'algo.{module}.yaml'
    return None


def model_details(row: Mapping, properties: Mapping) -> dict:
    """Derive compact details without loading model weights or running the trainer."""
    base = Path(row['path'])
    config = _config(base / 'configs/model.yaml')
    model = config or {}
    algo_path = _algo_path(base, row.get('module'))
    algo = _config(algo_path) if algo_path is not None else None
    count = None
    if algo is not None:
        lengths = [len(value) for value in algo.values() if isinstance(value, (list, tuple))]
        count = min(1, max(lengths, default=1)) if row.get('short') == 'yes' else max(lengths, default=1)
    elif config is not None and row.get('module_type') in ('factor', 'linear'):
        count = 1
    else:
        initial = properties.get('initial_training')
        if isinstance(initial, dict) and isinstance(members := initial.get('fit_members'), list):
            count = len({member for member in members if type(member) is int}) or None
    input_type = _value(model, 'input.type')
    kinds = _input_items(_value(model, 'input.combo.types')) if input_type == 'combo' else [input_type]
    details = [item for kind in kinds if kind in ('data', 'factor', 'hidden', 'final')
               for item in _input_items(_value(model, f'input.{kind}.types'))]
    return dict(model_num=count, model_dates=_date_count(base),
                submodels=_input_items(_value(model, 'model.submodels')),
                input_type=input_type if isinstance(input_type, str) else None,
                input_details=details, has_model_config=config is not None or algo is not None)


def _json_value(value):
    budget = 10000

    def walk(item, depth: int):
        nonlocal budget
        budget -= 1
        if depth > 32:
            return '…'
        if isinstance(item, dict):
            result = {}
            for key, value in item.items():
                if budget <= 0:
                    result['…'] = '…'
                    break
                result[str(key)] = walk(value, depth + 1)
            return result
        if isinstance(item, list):
            values = []
            for value in item:
                if budget <= 0:
                    values.append('…')
                    break
                values.append(walk(value, depth + 1))
            return values
        if item is None or isinstance(item, (str, int)) or isinstance(item, float) and math.isfinite(item):
            return item
        return str(item)

    return walk(value, 0)


def saved_model_config(row: Mapping) -> dict:
    """Return the build's saved model/algorithm settings, keyed by filename."""
    base = Path(row['path'])
    files = [base / 'configs/model.yaml', _algo_path(base, row.get('module'))]
    return {path.name: _json_value(config) for path in files
            if path is not None and (config := _config(path)) is not None}
