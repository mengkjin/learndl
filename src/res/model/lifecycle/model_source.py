"""Exact model references shared by hidden and final inputs."""
from __future__ import annotations

__all__ = [
    'parse_model_source',
    'model_source_path',
    'validate_model_source_path',
]

import re

from src.res.algo import AlgoModule
from src.res.model.core.model_path import ModelPath, PredictorPath
from src.res.model.lifecycle.schedule_resume import validate_saved_configs

_REFERENCE = re.compile(
    r'(?:(st)@)?(?:(nn|boost)@)?([A-Za-z][A-Za-z0-9_]*)@'
    r'([A-Za-z0-9_][A-Za-z0-9_.-]*)(?:@([1-9][0-9]*))?'
    r'(?:@(0|[1-9][0-9]*)@(best|last|swalast|swabest))?'
)


def parse_model_source(reference: str):
    """module@name[@directory_index][@model_num@submodel]; defaults are 1, 0, best."""
    match = _REFERENCE.fullmatch(reference) if isinstance(reference, str) else None
    if match is None:
        raise ValueError(f'Invalid model source {reference!r}; expected '
                         'module@model_name[@directory_index][@model_num@submodel] '
                         '(directory_index >= 1, default 1; model_num >= 0, default 0; '
                         'submodel best/last/swalast/swabest, default best)')
    short_test, declared_type, module, name, index, number, submodel = match.groups()
    number = number or '0'
    submodel = submodel or 'best'
    module_type = AlgoModule.module_type(module, raise_error=False)
    if module_type not in ('nn', 'boost') or (declared_type and declared_type != module_type):
        raise ValueError(f'Invalid or mismatched source model module: {reference}')
    return short_test, module_type, module, name, int(index or 1), int(number), submodel


def model_source_path(reference: str) -> PredictorPath:
    short_test, module_type, module, name, index, number, submodel = parse_model_source(reference)
    model = ModelPath(f'{"st@" if short_test else ""}{module_type}@{module}@{name}')
    model.with_new_index(int(index or 1))
    return validate_model_source_path(model, reference, number, submodel)


def validate_model_source_path(model: ModelPath, reference: str, number: int, submodel: str, *,
                               hidden: bool = False) -> PredictorPath:
    """Validate configuration and checkpoints at an already selected active directory."""
    from src.res.model.lifecycle.manager import ModelLifecycle
    model = ModelLifecycle.approved_path(model)
    if not model.base.is_dir():
        raise FileNotFoundError(f'Model source {reference}: training directory does not exist: {model.base}')
    validate_saved_configs(model)
    archive = model.archive(int(number))
    dates = sorted(path for path in archive.glob('*') if path.is_dir() and path.name.isdigit())
    if not dates:
        raise FileNotFoundError(f'Model source {reference}: model number {number} has no saved model dates: {archive}')
    checkpoints = ['state_dict.pt' if model.module_type == 'nn' else 'boost_dict.pt']
    if hidden and model.module_type == 'nn':
        from src.res.model.config.config import get_config_dict

        saved = get_config_dict(model.conf_file('model'))
        if saved.get('model.module.nn.boost_head'):
            head = saved.get('model.module.nn.boost_head.boost')
            if not isinstance(head, str) or not head:
                raise ValueError(f'Model source {reference}: saved boost head module is invalid')
            validate_saved_configs(model, boost_head=head)
            checkpoints.append('boost_head.pt')
    for date in dates:
        for checkpoint in checkpoints:
            path = date / submodel / checkpoint
            if not path.is_file():
                raise FileNotFoundError(f'Model source {reference}: checkpoint does not exist: {path}')
            if hidden and not path.stat().st_size:
                raise ValueError(f'Model source {reference}: checkpoint is empty: {path}')
    return PredictorPath(model.base, int(number), submodel)
