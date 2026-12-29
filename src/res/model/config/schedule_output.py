"""Keep model output names stable while checking their schedule ownership."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import portalocker

from src.res.model.identity.catalog import linear_directory_available
from src.res.model.identity.names import schedule_reference
from src.shared.model_provenance import metadata_path
from src.proj import PATH
from src.proj.env.schedules import find_schedule_path, schedule_matches, schedule_source

__all__ = ['saved_reference', 'linear_model_available', 'validate_model_source',
           'guard_model_source', 'save_model_source']


def _marker(model):
    return metadata_path(model.base, 'schedule_source.json')


def saved_reference(model) -> str | None:
    return schedule_reference(model.base)


def linear_model_available(model) -> bool:
    return linear_directory_available(model.base, model.model_clean_name)


def validate_model_source(model, source: Path) -> None:
    if model.model_clean_name != source.stem:
        raise ValueError(f'Model {model.base} does not belong to schedule {source}')
    marker = _marker(model)
    if marker.is_file():
        owner = json.loads(marker.read_text())['source']
        if owner != schedule_source(source):
            raise ValueError(f'Model {model.base} belongs to {owner}, not {schedule_source(source)}')
    elif model.base.is_dir() and len(schedule_matches(source.stem)) > 1:
        raise ValueError(f'Cannot identify the schedule that owns legacy model {model.base}: '
                         f'multiple configurations use {source.stem}')


@contextmanager
def guard_model_source(model, reference: str | None):
    source = find_schedule_path(reference)
    if source is None:
        yield None
        return
    directory = PATH.lc_machine / 'schedule_outputs'
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(source.stem.encode()).hexdigest()
    with portalocker.Lock(directory / f'{key}.lock', timeout=10):
        from src.res.model.lifecycle.schedule_resume import find_schedule_runs
        from src.res.model.core.model_path import ModelPath

        paths = {model.base: model}
        for short_test in (False, True):
            paths.update((p.base, p) for p in find_schedule_runs(source.stem, short_test=short_test))
        linear = PATH.model_linear / source.stem
        if linear.is_dir():
            paths[linear] = ModelPath(linear)
        for existing in paths.values():
            validate_model_source(existing, source)
        yield source


def save_model_source(model, source: Path) -> None:
    from src.res.model.lifecycle.training_history import write_json

    identity = schedule_source(source)
    write_json(_marker(model), {'source': identity, 'reference': identity.split('/', 1)[1]})
