"""Discover saved schedules and validate their persisted definitions before configuration."""
from __future__ import annotations

from collections.abc import Mapping
import re

import yaml

from src.proj import MACHINE, PATH
from src.res.model.core.model_path import ModelPath
from .parameter_input import get_config_dict

__all__ = ['find_schedule_runs', 'validate_saved_configs']


def find_schedule_runs(schedule_name: str, *, short_test: bool | None = None) -> list[ModelPath]:
    """Match the schedule across modules and indices, including incomplete folders."""
    if short_test is None:
        short_test = not MACHINE.cuda_server
    from src.proj.env.schedules import schedule_stem
    schedule_name = schedule_stem(schedule_name)
    roots = [PATH.model_st] if short_test else [PATH.model_nn, PATH.model_boost]
    suffix = re.compile(r'@' + re.escape(schedule_name) + r'(?:@(?P<index>\d+))?$')
    candidates = []
    for root in roots:
        for path in root.glob('*'):
            match = suffix.search(path.name)
            if (not path.is_dir() or not match
                    or (match['index'] is not None and int(match['index']) < 2)):
                continue
            try:
                model = ModelPath(path)
            except (ValueError, AssertionError):
                continue
            if model.model_clean_name == schedule_name:
                candidates.append(model)
    return sorted(candidates, key=lambda model: (model.model_name_index, model.full_name))


def validate_saved_configs(model: ModelPath, *, boost_head: str | None = None) -> None:
    """Missing saved configuration must not silently fall back to today's defaults."""
    keys = ['model', 'schedule', f'algo.{model.model_module}']
    if boost_head:
        keys.append(f'algo.{boost_head}')
    for key in keys:
        path = model.conf_file(key)
        if not path.is_file():
            raise FileNotFoundError(f'Cannot resume: saved configuration is missing: {path}')
        try:
            value = yaml.safe_load(path.read_text())
            if not isinstance(value, Mapping):
                raise ValueError('expected a YAML mapping')
            if key in ('model', 'schedule'):
                fields = get_config_dict(dict(value))
                module = fields.get('model.module')
                if key == 'model' and module is None:
                    raise ValueError('saved model.module is missing')
                if module is not None:
                    module = str(module).lower().replace('/', '@')
                    if module in ('nn', 'boost'):
                        module = fields.get(f'model.module.{module}')
                    if module not in (model.model_module, model.full_module_name):
                        raise ValueError(f'saved module {module!r} does not match {model.full_module_name}')
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f'Cannot resume: saved configuration is corrupt or unreadable: {path}') from exc
