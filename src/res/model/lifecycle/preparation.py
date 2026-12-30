"""Prepare a selected model build for training, testing or prediction."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from src.res.model.bindings import factories
from src.proj import Const, MACHINE
from src.res.model.config.parameter_input import get_config_dict
from src.res.model.config.phases import limit_phase_budget
from src.res.model.config.schedule_output import guard_model_source, saved_reference, save_model_source
from .state import LifecycleState

if TYPE_CHECKING:
    from src.res.model.config.config import ModelConfig
    from .hidden_source import HiddenSource

__all__ = ['start_model', 'non_production_end']


def non_production_end(config: ModelConfig) -> int | None:
    """Cap non-production NN/boost dates, except when promoting the active production candidate."""
    manager = LifecycleState(config.base_path.base)
    if manager.is_registered() or (config.lifecycle_promotion and manager.state.get('promotion_stage') == 'production'):
        return None
    return int(Const.Model.non_production_updates['end_date'])


def start_model(config: ModelConfig, *, before_prepare: Callable[[ModelConfig], None] | None = None) -> ModelConfig:
    """Select a run, check admission, then prepare the selected build under its locks."""
    config.start_time = datetime.now()
    config.process_parser()
    from src.res.model.lifecycle.hidden_source import check_retired

    check_retired(config.base_path, phase='setup')
    if 'fit' in config.queue_of_stages and MACHINE.cuda_server:
        factories.services().require_training_cuda()
    if before_prepare is not None:
        before_prepare(config)

    reference = config.model_config.schedule_name
    if reference is None and config.module_type == 'linear':
        reference = saved_reference(config.base_path) or config.base_path.model_clean_name
    with guard_model_source(config.base_path, reference) as source:
        return _prepare_model(config, source)


def _prepare_model(config: ModelConfig, source: Path | None) -> ModelConfig:
    """Resolve hidden inputs and pin their source builds before changing the downstream build."""
    from src.shared.model_provenance import metadata_path, read_properties
    from src.res.model.lifecycle.hidden_source import check_retired, hold_hidden_sources, resolve_hidden_sources

    model = config.base_path
    binding = metadata_path(model.base, 'hidden_sources.json')
    if config.prepared_build and not binding.is_file():
        raise ValueError('Prepared replacement is missing its hidden binding')
    if not config.input_hidden_types and not binding.is_file():
        saved = get_config_dict(model.conf_file('model'))
        if (saved.get('input.hidden.types') and
                (saved.get('input.type') == 'hidden' or
                 (saved.get('input.type') == 'combo' and 'hidden' in saved.get('input.combo.types', [])))):
            raise ValueError('Saved hidden inputs cannot be removed from an existing model build')
        if model.base.is_dir() and model.module_type in ('nn', 'boost'):
            with LifecycleState(model.base).lock(existing_only=True):
                check_retired(model, phase='setup')
                return _prepare_model_files(config, source)
        return _prepare_model_files(config, source)
    mutation = nullcontext() if model.base.is_dir() else factories.services().dependency_change(model.base)
    with mutation, LifecycleState(model.base).lock():
        has_outputs = (any(model.archive().glob('*/*/*/*.pt'))
                       or metadata_path(model.base, 'model_manifest.json').exists()
                       or metadata_path(model.base, 'evaluation_manifest.json').exists())
        identity = read_properties(metadata_path(model.base, 'property.jsonl')).get('build', {})
        if config.prepared_build and (identity.get('fingerprint') != config.prepared_build
                                      or has_outputs or not binding.is_file()):
            raise ValueError('Prepared hidden replacement no longer matches its empty target build')
        start_fit = 'fit' in config.queue_of_stages and not config.is_resuming
        fresh = start_fit and not has_outputs and not model.conf_file('model').exists()
        selected = resolve_hidden_sources(model, config.input_hidden_types, phase='setup', initial=fresh)
        if start_fit and has_outputs:
            raise ValueError('A fresh hidden training run requires a new downstream build directory')
        with hold_hidden_sources(model, selected, phase='setup'):
            prepared = _prepare_model_files(config, source, hidden=selected)
            config.value_dict['setup_hidden_build'] = read_properties(
                metadata_path(model.base, 'property.jsonl'))['build']['fingerprint']
            return prepared


def _prepare_model_files(config: ModelConfig, source: Path | None, *,
                         hidden: tuple[HiddenSource, ...] | None = None) -> ModelConfig:
    """Validate the selected build, apply lifecycle budgets and save the effective configuration."""
    from src.res.model.lifecycle.resume_validation import validate_resume
    from src.res.model.lifecycle.hidden_source import persist_hidden_sources
    from src.res.model.identity.model_identity import build_identity
    LifecycleState.validate_entry(config)
    if not config.lifecycle_repair:
        validate_resume(config)
    existed = config.base_path.base.exists()
    new_fit = hidden is None and 'fit' in config.queue_of_stages and not config.is_resuming
    reset = new_fit and existed
    overwrite = (config.short_test or config.module_type == 'linear') and not config.preserve_saved_config
    changing = not existed or reset or overwrite or not config.base_path.conf_file('model').is_file()
    with factories.services().dependency_change(config.base_path.base) if changing else nullcontext():
        if new_fit and config.base_path.base.exists():
            if not config.short_test and not config.base_path.is_null_model and config.base_path.is_resumable:
                raise Exception(f"{config.model_name} resumable , re-train has to delete folder manually")
            config.base_path.clear_model_path()
            config.logger.alert1(f"{config.base_path} is cleared", vb=1)

        if config.module_type == 'linear':
            from src.res.model.lifecycle.linear_lifecycle import prepare_linear_run
            prepare_linear_run(config)
        if hidden is not None:
            build_identity(config.base_path.base, fresh=not config.base_path.conf_file('model').exists())
            persist_hidden_sources(config.base_path, hidden)
        before_lifecycle = config.Param.copy()
        LifecycleState.prepare(config)
        config.model_config.trace.normalize(before_lifecycle, config.Param, 'lifecycle_budget')
        if config.training_phases:
            # Quick exploration can lower max_epoch after saving the full training target.
            before_budget = config.Param.copy()
            config['train.phases'] = limit_phase_budget(config.training_phases, config.max_epoch)
            config.model_config.trace.normalize(before_budget, config.Param, 'runtime_phase_budget')
        config.base_path.mkdir(model_nums=config.model_num_list, exist_ok=True)
        if source is not None:
            save_model_source(config.base_path, source)
        if hidden is None:
            build_identity(config.base_path.base, fresh=not existed, reset=reset)
        dump_kwargs = {'overwrite': overwrite, 'vb_level': 'never'}
        LifecycleState.dump_training_config(config, dump_kwargs)
        config.schedule_config.Param.dump_yaml(config.base_path.conf_file("schedule"), **dump_kwargs)
        config.algo_config.Param.dump_yaml(config.base_path.conf_file(f"algo.{config.algo_config.model_module}"),
                                           **dump_kwargs)
        if config.boost_head_config:
            config.boost_head_config.Param.dump_yaml(
                config.base_path.conf_file(f"algo.{config.boost_head_config.model_module}"), **dump_kwargs)
    return config
