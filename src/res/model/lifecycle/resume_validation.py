"""Validate stored training artifacts before resuming instead of silently starting over."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from src.proj import Load

__all__ = ['resume_weight_paths', 'validate_resume']


def resume_weight_paths(archive: Path, config) -> list[Path]:
    """Check materialized date directories without deserializing any tensors."""
    from src.res.model.lifecycle.manager import ModelLifecycle

    dates = sorted(path for path in archive.glob('*/*')
                   if path.name.isdigit() and path.parent.name.isdigit() and path.is_dir())
    if not dates:
        return []
    required = sorted(ModelLifecycle.required_weights(config))
    paths = [date / submodel / name for date in dates for submodel in config.submodels for name in required]
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f'Cannot resume: saved model is missing or empty: {path}')
    return paths


def validate_resume(config) -> None:
    if not config.is_resuming or 'fit' not in config.queue_of_stages or config.base_path.is_null_model:
        return
    base = config.base_path
    if not base.base.is_dir():
        raise FileNotFoundError(f'Cannot resume: training directory does not exist: {base.base}')
    if not base.conf_file('model').is_file():
        raise FileNotFoundError(f'Cannot resume: model configuration is missing: {base.conf_file("model")}')
    paths = resume_weight_paths(base.archive(), config)
    if not paths:
        from src.ops.scheduling.training_maintenance import allows_empty_fit_resume

        if allows_empty_fit_resume():
            return
        raise FileNotFoundError(f'Cannot resume: no saved models in {base.archive()}')
    for path in paths:
        try:
            value = Load.torch(path, map_location='cpu')
            if not isinstance(value, Mapping) or not value:
                raise ValueError('expected a non-empty model dictionary')
            del value
        except Exception as exc:
            raise ValueError(f'Cannot resume: saved model is corrupt or unreadable: {path}') from exc
