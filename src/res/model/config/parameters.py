"""Resolve model parameter precedence and record each effective value's source."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeAlias

from src.proj import PATH, Base
from src.proj.env.schedules import schedule_matches, schedule_stem
from src.res.model.identity.names import model_module_type

from .parameter_input import get_config_dict
from .provenance import ConfigOrigin, ConfigTrace
from .schedule import ScheduleConfig

if TYPE_CHECKING:
    from .config import BaseModelConfig

__all__ = ['ConfigSourceOption', 'apply_model_overrides', 'load_model_params', 'select_model_params']

ConfigSourceOption: TypeAlias = Literal['current', 'default']


def select_model_params(config: BaseModelConfig, option: ConfigSourceOption) -> Base.FlattenDict:
    config.using_saved_model_params = False
    linear = config.base_path and config.base_path.module_type == 'linear'
    saved = None if linear or config.start_with_none else config.resumed_config_param()
    config.using_saved_model_params = saved is not None
    config.saved_model_keys = {key for key, value in saved.items() if value is not None} if saved else set()
    if saved is not None:
        path = config.base_path.conf_file('model')
        config.trace = ConfigTrace(saved, ConfigOrigin.from_file('saved_model', path))
        return saved
    if option == 'current' and not linear:
        params = config.current_config_param()
        config.trace = ConfigTrace(params, ConfigOrigin('current_model_config'))
        for key in params.keys():
            path = PATH.conf / 'model' / f"{key.partition('.')[0]}.yaml"
            config.trace.origins[key] = ConfigOrigin.from_file('current_model_config', path)
        return params
    params = config.default_config_param().copy()
    config.trace = ConfigTrace(params, ConfigOrigin('model_defaults'))
    for key in params.keys():
        file = 'optional.yaml' if key in config.OPTIONAL_CONFIG_PARAM.flattened else 'required.yaml'
        config.trace.origins[key] = ConfigOrigin.from_file('model_defaults', PATH.conf / 'model' / 'default' / file)
    return params


def load_model_params(config: BaseModelConfig) -> None:
    if config.force_module:
        assert not config.schedule_name, \
            f"force_module [{config.force_module}] is provided, but schedule_name [{config.schedule_name}] is also provided"
        assert not config.base_path.full_module_name, \
            f"force_module [{config.force_module}] is provided, but base_path.full_module_name [{config.base_path.full_module_name}] is also provided"

    if config.schedule_name:
        # case 1: with schedule name, load schedule config first, then resume or load default config
        assert ScheduleConfig.check_name_exist(config.schedule_name), f"schedule_name [{config.schedule_name}] does not exist"
        config.Param = config.optional_load_params("default")
        config['model.name'] = schedule_stem(config.schedule_name)
        config.trace.origins['model.name'] = ConfigOrigin('schedule_identity')
    else:
        # case 2: without schedule name, resume or load current config first, then adjust according to force_module, then check schedule name conflict
        config.Param = config.optional_load_params("current")
        if config.force_module:
            config.logger.alert1(f"force_module [{config.force_module}] is provided, will use it to load config" , vb = 1)
            config['model.module'] = config.force_module
            config['model.name'] = ''
            config.trace.origins.update(dict.fromkeys(('model.module', 'model.name'), ConfigOrigin('runtime_override')))
        assert config.base_path or not (config['model.name'] and schedule_matches(config['model.name'])), \
            f"base_path is not provided, but model.name [{config['model.name']}] is owned by a schedule model, and must not be used as a model name"
    config.schedule_config = ScheduleConfig(config.base_path, config.schedule_name, indent=config.indent, vb_level=config.vb_level)


def apply_model_overrides(config: BaseModelConfig) -> None:
    model_module_candidate = {
        "base_path": config.base_path.full_module_name,
        "force_module": str(config.force_module).lower().replace(" ", "").replace("/", "@") if config.force_module else None,
        "schedule": config.schedule_name and config.schedule_config.get("model.module", None),
    }
    def canonical_module(value: str) -> str:
        value = value.lower().replace(" ", "").replace("/", "@")
        # A retired NN/boost module cannot resolve to a factor on a saved training path.
        kind = model_module_type(value, lookup_factor=not config.base_path.requires_fit)
        if value == kind:
            value = config[f"model.module.{kind}"]
        return value if "@" in value else f"{kind}@{value}"

    assert len({canonical_module(v) for v in model_module_candidate.values() if v}) <= 1, (
        f"only one of base_path , force_module , schedule can be provided, but got {model_module_candidate}"
    )
    identity_sources = {'base_path': ConfigOrigin('model_path'),
                        'force_module': ConfigOrigin('runtime_override'),
                        'schedule': config.schedule_config.origin}
    selected = next(((key, module) for key, module in model_module_candidate.items() if module), None)
    if selected is not None:
        key, module = selected
        saved_module = config.Param.get('model.module') if 'model.module' in config.saved_model_keys else None
        if saved_module is None or canonical_module(saved_module) != canonical_module(module):
            config.trace.overlay(config.Param, {'model.module': module}, identity_sources[key])

    runtime = ConfigOrigin('runtime_override')
    short_test_origin = runtime
    if config.base_path and config.base_path.is_short_test:
        config.override["env.short_test"] = True
        short_test_origin = ConfigOrigin('model_path')
    elif (short_test := config.override.pop("short_test", None)) is not None:
        config.override["env.short_test"] = short_test
    elif config.should_be_short_test and ("env.short_test" not in config.override):
        config.override["env.short_test"] = True
        short_test_origin = ConfigOrigin('host_defaults')
    if "env.short_test" in config.override:
        config.trace.overlay(config.Param, {'env.short_test': config.override.pop("env.short_test")}, short_test_origin)
    # Stored phase plans and their training budget must stay together.
    phase_key, budget_key = 'train.phases', 'train.max_epoch'
    phases, phase_budget = config.Param.get(phase_key), config.Param.get(budget_key)
    phase_origin, budget_origin = config.trace.origin(phase_key), config.trace.origin(budget_key)
    schedule_origin = config.schedule_config.origin
    if not config.using_saved_model_params:
        if phase_key in config.schedule_config.Param:
            phases, phase_origin = config.schedule_config[phase_key], schedule_origin
        if budget_key in config.schedule_config.Param:
            phase_budget, budget_origin = config.schedule_config[budget_key], schedule_origin
    if config.short_test:
        config.logger.alert1('Short test is enabled, will update conditional config', vb=1)
        config.trace.overlay(config.Param, config.Param.get('conditional.short_test', {}),
                           ConfigOrigin('short_test_conditional'))

    scheduler_key = 'train.trainer.scheduler'
    schedule_scheduler = config.schedule_config.get(scheduler_key, {})
    previous_scheduler = config.Param.get(scheduler_key, {})
    preserve = config.saved_model_keys
    scheduler_changes = (schedule_scheduler.get('name') and
                         schedule_scheduler['name'] != previous_scheduler.get('name'))
    if scheduler_changes and f'{scheduler_key}.name' in preserve:
        preserve = preserve | {key for key in config.schedule_config.Param.keys()
                               if key == scheduler_key or key.startswith(scheduler_key + '.')}
    config.trace.overlay(config.Param, dict(config.schedule_config.Param), schedule_origin, preserve=preserve)
    if scheduler_changes and f'{scheduler_key}.name' not in preserve:
        config.trace.overlay(config.Param, {scheduler_key: schedule_scheduler}, schedule_origin,
                           relevant_only=False, replace=scheduler_key)

    # An explicitly selected current NN schedule may refresh just the recovery callback.
    activation_key = 'callbacks.ActivationCheckpointing'
    if activation_key in config.schedule_config.Param and activation_key not in preserve:
        config.trace.overlay(config.Param, {activation_key: config.schedule_config[activation_key]},
                           schedule_origin, relevant_only=False)
    if config.base_path and config.schedule_name and config.module_type == 'nn':
        current_path = ScheduleConfig.find_path(None, config.schedule_name)
        current_schedule = get_config_dict(current_path)
        if activation_key in current_schedule:
            origin = ConfigOrigin.from_file('current_schedule_recovery', current_path)
            config.trace.overlay(config.Param, {activation_key: current_schedule[activation_key]},
                               origin, relevant_only=False)
            config.logger.alert1(
                f'Using {activation_key} from current schedule {current_path}: '
                f'{config.Param[activation_key]}', vb=1)
    if config.model_module == 'transformer':
        config.logger.alert1('Model module is transformer, will update conditional config', vb=1)
        config.trace.overlay(config.Param, config.Param.get('conditional.transformer', {}),
                           ConfigOrigin('transformer_conditional'))

    explicit = get_config_dict(config.override)
    requested_scheduler = explicit.get(scheduler_key, {})
    previous_scheduler = config.Param.get(scheduler_key, {})
    replace_scheduler = (requested_scheduler.get('name') is not None
                         and requested_scheduler['name'] != previous_scheduler.get('name'))
    config.trace.overlay(config.Param, config.override, runtime)
    if activation_key in explicit:
        config.trace.overlay(config.Param, {activation_key: explicit[activation_key]}, runtime, relevant_only=False)
    if phase_key in explicit:
        phases, phase_origin = explicit[phase_key], runtime
    config.trace.overlay(config.Param, {phase_key: phases}, phase_origin, relevant_only=False)
    if phases is not None:
        if budget_key in explicit:
            phase_budget, budget_origin = explicit[budget_key], runtime
        config.trace.overlay(config.Param, {budget_key: phase_budget}, budget_origin)
    for key in ('train.swa.epochs', 'train.swa.lr_ratio'):
        if key in explicit:
            config.trace.overlay(config.Param, {key: explicit[key]}, runtime, relevant_only=False)
        elif key in config.schedule_config.Param and key not in preserve:
            config.trace.overlay(config.Param, {key: config.schedule_config[key]}, schedule_origin, relevant_only=False)
    if requested_scheduler:
        config.trace.overlay(config.Param, {scheduler_key: requested_scheduler}, runtime,
                           relevant_only=False, replace=scheduler_key if replace_scheduler else None)
