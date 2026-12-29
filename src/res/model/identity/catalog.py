"""Enumerate saved models in the trainer's selection order."""
from __future__ import annotations

from pathlib import Path

from src.proj.env.path import PATH
from src.proj.env.schedules import is_linear_schedule

from .names import schedule_reference, split_full_name

__all__ = ['available_models', 'linear_directory_available']


def linear_directory_available(folder: Path, name: str) -> bool:
    return is_linear_schedule(schedule_reference(folder) or name)


def available_models(include_short_test: bool = False, include_factors: bool = False) -> list[str]:
    """Return sorted names per root, preserving the trainer's @ notation and filters."""
    roots = [PATH.model_nn, PATH.model_boost, PATH.model_linear]
    if include_short_test:
        roots.append(PATH.model_st)
    if include_factors:
        roots.append(PATH.model_factor)
    names = []
    for root in roots:
        for folder in sorted(root.glob('*')):
            if folder.name.startswith('.') or not folder.is_dir():
                continue
            name = f'{root.name}@{folder.name}'
            short, kind, _, clean, _ = split_full_name(name.replace('\\', '@'))
            if kind == 'linear':
                base = PATH.model_st / f'linear@{clean}' if short else PATH.model_linear / clean
                if not linear_directory_available(base, clean):
                    continue
            names.append(name)
    return names
