"""
ModelConfg: The all-in-one config class for model training and inference.
It includes:
1. model config
2. algo config
3. schedule config
"""

from __future__ import annotations
import os, random, torch
import numpy as np

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import cache, cached_property
from pathlib import Path
from typing import Any , Literal , cast , TypeAlias , get_args, TYPE_CHECKING

from src.shared.class_property import class_property
from src.proj import PATH, MACHINE, Const, Proj , Base
from src.proj.env.schedules import find_schedule_path, schedule_matches, schedule_stem
from src.proj.util.functional.device import Device
from src.res.algo import AlgoModule
if TYPE_CHECKING:
    from src.res.factor.calculator import FactorCalculator

from src.res.model.runtime.config.phases import PhaseOptions, limit_phase_budget, uses_global2top, validate_phase_plan
from src.res.model.runtime.config.status_logger import rename_status_callback
from .provenance import ConfigOrigin, ConfigTrace
from src.res.model.runtime.label_spec import LabelSpec, parse_labels
from src.res.model.runtime.core import ModelPath , model_module_type, is_null_module_type

__all__ = ['ModelConfig']

ConfigSourceOption : TypeAlias = Literal['current' , 'default']
InputType : TypeAlias = Literal['data' , 'hidden' , 'factor' , 'final', 'combo']
SampleMethod : TypeAlias = Literal['sequential' , 'both_shuffle' , 'train_shuffle']
ShuffleOption : TypeAlias = Literal['static' , 'init' , 'epoch']

def get_config_dict(input: dict | Path | list[Path] | Base.FlattenDict | None) -> Base.FlattenDict:
    """
    get flattened config dict from input
    keep nested keys if they are in the input or are not all lowercase
    """
    def keep_nested(k: str) -> bool:
        exclude_keys = ('input.sequence.lens' , 'input.sequence.steps' , 'input.factor.types' ,
                        'train.criterion.loss' , 'train.criterion.accuracy' , 'train.criterion.multilosses' ,
                        'train.trainer.optimizer.param' , 'train.phases' ,
                        'train.boost.param' , 'train.boost.weight' , 'train.boost.valid_metric')
        return (k.endswith(exclude_keys) or not k.islower())
    config = input if isinstance(input, Base.FlattenDict) else Base.FlattenDict.from_input(input, keep_nested=keep_nested)
    renamed = rename_status_callback(dict(config))
    return config if renamed == dict(config) else Base.FlattenDict.from_input(renamed, keep_nested=keep_nested)

class ScheduleConfig(Base.BoundLogger , Base.CacheProps):
    """load schedule config from config/schedule/current or .local_resources/shared/schedule_model/schedule or the model's base_path"""
    def __init__(
        self, base_path: ModelPath | None = None, 
        schedule_name: str | None = None, model_name: Any | None = None , * , 
        indent: int = 1 , vb_level: Base.lit.VerbosityLevel = 2, **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.base_path = base_path
        self.schedule_name = schedule_name
        if model_name:
            assert model_name == (schedule_stem(schedule_name) if schedule_name else None) or not ScheduleConfig.check_name_exist(model_name), \
                f"model_name [{model_name}] is not the same as schedule_name [{schedule_name}]"
        if base_path and schedule_name:
            from ..schedule_output import validate_model_source
            source = find_schedule_path(schedule_name)
            if source is not None:
                validate_model_source(base_path, source)
        self.source_path = self.find_path(self.base_path, self.schedule_name)
        self.Param, self.origin, self.dataset_manifest = self._resolve_params(
            self.base_path, self.schedule_name, self.source_path,
        )

    def __getitem__(self, key: str) -> Any:
        return self.Param[key]

    def __setitem__(self, key: str, value: Any):
        self.Param[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.Param.get(key, default)

    def get_config_dict(self, base_path: ModelPath | None = None, schedule_name: str | None = None) -> Base.FlattenDict:
        path = self.find_path(base_path, schedule_name)
        return self._resolve_params(base_path, schedule_name, path)[0]

    def _resolve_params(self, base_path: ModelPath | None, schedule_name: str | None,
                        path: Path | None) -> tuple[Base.FlattenDict, ConfigOrigin, Path | None]:
        saved = bool(base_path and base_path.module_type != 'linear')
        origin = ConfigOrigin.from_file('saved_schedule' if saved else 'current_schedule', path)
        manifest = None
        config = get_config_dict(path)
        if source := config.get('factor_sequence_source'):
            from src.res.model.experiment.factor_sequence.worklist import resolve_schedule
            config = get_config_dict(resolve_schedule(
                source, config['model.module'], schedule_stem(schedule_name) if schedule_name else None,
                mode=config.get('factor_sequence_mode'),
            ))
            campaign = (PATH.lc_share / 'factor_sequence' / f'{source}.json' if source.startswith('repaired_')
                        else PATH.rslt_custom / 'factor_sequence' / source / 'walk_forward.json')
            origin = ConfigOrigin.from_file('generated_factor_sequence_schedule', campaign)
            if dataset := config.get('input.factor_sequence.dataset'):
                manifest = Path(dataset) / 'manifest.json'
        if not base_path and config:
            self.logger.alert1(f'Using schedule name "{schedule_name}" to load config', vb=1)
        if schedule_name and config:
            model_name = schedule_stem(schedule_name)
            if 'model.name' in config and config['model.name'] != model_name:
                self.logger.alert2(f'model.name {config["model.name"]} is not the same as schedule_name {schedule_name}', vb=1)
            config.update({'model.name': model_name}, relevant_only=False)
        return config, origin, manifest

    @classmethod
    def find_path(cls , base_path: ModelPath | None = None, name: str | None = None) -> Path | None:
        if base_path:
            if base_path.module_type == 'linear':
                from ..schedule_output import saved_reference
                reference = name or saved_reference(base_path) or base_path.model_clean_name
                path = find_schedule_path(reference)
                if path is None or not path.is_relative_to(PATH.sched_linear):
                    raise FileNotFoundError(f'Linear schedule is required: {reference}')
                return path
            config_path = base_path.conf_file("schedule")
            return config_path if config_path.exists() else None
        else:
            return find_schedule_path(name)

    @classmethod
    def check_name_exist(cls , model_name: str | None = None) -> bool:
        if not model_name:
            return False
        path = cls.find_path(None, model_name)
        return True if path else False

@cache
def _default_parameters(path: Path) -> Base.FlattenDict:
    """Parse each default config when first needed by a model."""
    return get_config_dict(path)


class BaseModelConfig(Base.BoundLogger , Base.CacheProps):
    CONFIG_LIST = ["env", "model", "input", "train", "callbacks", "conditional"]
    @class_property
    def REQUIRED_CONFIG_PARAM() -> Base.FlattenDict:
        return _default_parameters(PATH.conf / 'model' / 'default' / 'required.yaml')

    @class_property
    def OPTIONAL_CONFIG_PARAM() -> Base.FlattenDict:
        return _default_parameters(PATH.conf / 'model' / 'default' / 'optional.yaml')

    def __init__(
        self, base_path: ModelPath | Base.strPath | None = None, *,
        module: str | None = None, schedule_name: str | None = None, override=None,
        resume_saved_config: bool = False,
        indent: int = 1 , vb_level: Base.lit.VerbosityLevel = 2, **kwargs,
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.resume_saved_config = resume_saved_config
        self.base_path = ModelPath(base_path)
        self.start_with_none = not self.base_path
        self.force_module = module
        self.schedule_name = schedule_name
        self.override = rename_status_callback((override or {}) | kwargs)
        self.load_params()
        self.override_params()
        before_validation = self.Param.copy()
        self.check_validity()
        self.trace.normalize(before_validation, self.Param, 'model_validation')
        
    def __bool__(self):
        return True

    def __repr__(self):
        return f"{self.__class__.__name__}(base_path={self.base_path})"

    def __getitem__(self, key: str) -> Any:
        if key in self.REQUIRED_CONFIG_PARAM:
            return self.Param[key]
        else:
            return self.Param.get(key, self.OPTIONAL_CONFIG_PARAM.get(key))

    def __setitem__(self, key: str, value: Any):
        self.Param[key] = value

    def resumed_config_param(self) -> Base.FlattenDict | None:
        if (self.base_path and self.base_path.module_type != "linear" and not self.base_path.is_null_model
                and (not self.short_test or self.resume_saved_config)):
            conf_file = self.base_path.conf_file("model")
            return get_config_dict(conf_file) if conf_file.exists() else None
        else:
            return None

    def default_config_param(self) -> Base.FlattenDict:
        return self.REQUIRED_CONFIG_PARAM.combine_with(self.OPTIONAL_CONFIG_PARAM)
        
    def current_config_param(self) -> Base.FlattenDict:
        return get_config_dict([PATH.conf.joinpath("model", f"{cfg}.yaml") for cfg in self.CONFIG_LIST])

    def optional_load_params(self, option: ConfigSourceOption) -> Base.FlattenDict:
        self.using_saved_model_params = False
        linear = self.base_path and self.base_path.module_type == 'linear'
        saved = None if linear or self.start_with_none else self.resumed_config_param()
        self.using_saved_model_params = saved is not None
        self.saved_model_keys = {key for key, value in saved.items() if value is not None} if saved else set()
        if saved is not None:
            path = self.base_path.conf_file('model')
            self.trace = ConfigTrace(saved, ConfigOrigin.from_file('saved_model', path))
            return saved
        if option == 'current' and not linear:
            params = self.current_config_param()
            self.trace = ConfigTrace(params, ConfigOrigin('current_model_config'))
            for key in params.keys():
                path = PATH.conf / 'model' / f"{key.partition('.')[0]}.yaml"
                self.trace.origins[key] = ConfigOrigin.from_file('current_model_config', path)
            return params
        params = self.default_config_param().copy()
        self.trace = ConfigTrace(params, ConfigOrigin('model_defaults'))
        for key in params.keys():
            file = 'optional.yaml' if key in self.OPTIONAL_CONFIG_PARAM.flattened else 'required.yaml'
            self.trace.origins[key] = ConfigOrigin.from_file('model_defaults', PATH.conf / 'model' / 'default' / file)
        return params

    def load_params(self):
        if self.force_module:
            assert not self.schedule_name, \
                f"force_module [{self.force_module}] is provided, but schedule_name [{self.schedule_name}] is also provided"
            assert not self.base_path.full_module_name, \
                f"force_module [{self.force_module}] is provided, but base_path.full_module_name [{self.base_path.full_module_name}] is also provided"

        if self.schedule_name:
            # case 1: with schedule name, load schedule config first, then resume or load default config
            assert ScheduleConfig.check_name_exist(self.schedule_name), f"schedule_name [{self.schedule_name}] does not exist"
            self.Param = self.optional_load_params("default")
            self['model.name'] = schedule_stem(self.schedule_name)
            self.trace.origins['model.name'] = ConfigOrigin('schedule_identity')
        else:
            # case 2: without schedule name, resume or load current config first, then adjust according to force_module, then check schedule name conflict
            self.Param = self.optional_load_params("current")
            if self.force_module:
                self.logger.alert1(f"force_module [{self.force_module}] is provided, will use it to load config" , vb = 1)
                self['model.module'] = self.force_module
                self['model.name'] = ''
                self.trace.origins.update(dict.fromkeys(('model.module', 'model.name'), ConfigOrigin('runtime_override')))
            assert self.base_path or not (self['model.name'] and schedule_matches(self['model.name'])), \
                f"base_path is not provided, but model.name [{self['model.name']}] is owned by a schedule model, and must not be used as a model name"
        self.schedule_config = ScheduleConfig(self.base_path, self.schedule_name, indent=self.indent, vb_level=self.vb_level)
        return self

    def override_params(self):
        model_module_candidate = {
            "base_path": self.base_path.full_module_name,
            "force_module": str(self.force_module).lower().replace(" ", "").replace("/", "@") if self.force_module else None,
            "schedule": self.schedule_name and self.schedule_config.get("model.module", None),
        }
        def canonical_module(value: str) -> str:
            value = value.lower().replace(" ", "").replace("/", "@")
            kind = model_module_type(value)
            if value == kind:
                value = self[f"model.module.{kind}"]
            return value if "@" in value else f"{kind}@{value}"

        assert len({canonical_module(v) for v in model_module_candidate.values() if v}) <= 1, (
            f"only one of base_path , force_module , schedule can be provided, but got {model_module_candidate}"
        )
        identity_sources = {'base_path': ConfigOrigin('model_path'),
                            'force_module': ConfigOrigin('runtime_override'),
                            'schedule': self.schedule_config.origin}
        selected = next(((key, module) for key, module in model_module_candidate.items() if module), None)
        if selected is not None:
            key, module = selected
            saved_module = self.Param.get('model.module') if 'model.module' in self.saved_model_keys else None
            if saved_module is None or canonical_module(saved_module) != canonical_module(module):
                self.trace.overlay(self.Param, {'model.module': module}, identity_sources[key])

        runtime = ConfigOrigin('runtime_override')
        short_test_origin = runtime
        if self.base_path and self.base_path.is_short_test:
            self.override["env.short_test"] = True
            short_test_origin = ConfigOrigin('model_path')
        elif (short_test := self.override.pop("short_test", None)) is not None:
            self.override["env.short_test"] = short_test
        elif self.should_be_short_test and ("env.short_test" not in self.override):
            self.override["env.short_test"] = True
            short_test_origin = ConfigOrigin('host_defaults')
        if "env.short_test" in self.override:
            self.trace.overlay(self.Param, {'env.short_test': self.override.pop("env.short_test")}, short_test_origin)
        # Stored phase plans and their training budget must stay together.
        phase_key, budget_key = 'train.phases', 'train.max_epoch'
        phases, phase_budget = self.Param.get(phase_key), self.Param.get(budget_key)
        phase_origin, budget_origin = self.trace.origin(phase_key), self.trace.origin(budget_key)
        schedule_origin = self.schedule_config.origin
        if not self.using_saved_model_params:
            if phase_key in self.schedule_config.Param:
                phases, phase_origin = self.schedule_config[phase_key], schedule_origin
            if budget_key in self.schedule_config.Param:
                phase_budget, budget_origin = self.schedule_config[budget_key], schedule_origin
        if self.short_test:
            self.logger.alert1('Short test is enabled, will update conditional config', vb=1)
            self.trace.overlay(self.Param, self.Param.get('conditional.short_test', {}),
                               ConfigOrigin('short_test_conditional'))

        scheduler_key = 'train.trainer.scheduler'
        schedule_scheduler = self.schedule_config.get(scheduler_key, {})
        previous_scheduler = self.Param.get(scheduler_key, {})
        preserve = self.saved_model_keys
        scheduler_changes = (schedule_scheduler.get('name') and
                             schedule_scheduler['name'] != previous_scheduler.get('name'))
        if scheduler_changes and f'{scheduler_key}.name' in preserve:
            preserve = preserve | {key for key in self.schedule_config.Param.keys()
                                   if key == scheduler_key or key.startswith(scheduler_key + '.')}
        self.trace.overlay(self.Param, dict(self.schedule_config.Param), schedule_origin, preserve=preserve)
        if scheduler_changes and f'{scheduler_key}.name' not in preserve:
            self.trace.overlay(self.Param, {scheduler_key: schedule_scheduler}, schedule_origin,
                               relevant_only=False, replace=scheduler_key)

        # An explicitly selected current NN schedule may refresh just the recovery callback.
        activation_key = 'callbacks.ActivationCheckpointing'
        if activation_key in self.schedule_config.Param and activation_key not in preserve:
            self.trace.overlay(self.Param, {activation_key: self.schedule_config[activation_key]},
                               schedule_origin, relevant_only=False)
        if self.base_path and self.schedule_name and self.module_type == 'nn':
            current_path = ScheduleConfig.find_path(None, self.schedule_name)
            current_schedule = get_config_dict(current_path)
            if activation_key in current_schedule:
                origin = ConfigOrigin.from_file('current_schedule_recovery', current_path)
                self.trace.overlay(self.Param, {activation_key: current_schedule[activation_key]},
                                   origin, relevant_only=False)
                self.logger.alert1(
                    f'Using {activation_key} from current schedule {current_path}: '
                    f'{self.Param[activation_key]}', vb=1)
        if self.model_module == 'transformer':
            self.logger.alert1('Model module is transformer, will update conditional config', vb=1)
            self.trace.overlay(self.Param, self.Param.get('conditional.transformer', {}),
                               ConfigOrigin('transformer_conditional'))

        explicit = get_config_dict(self.override)
        requested_scheduler = explicit.get(scheduler_key, {})
        previous_scheduler = self.Param.get(scheduler_key, {})
        replace_scheduler = (requested_scheduler.get('name') is not None
                             and requested_scheduler['name'] != previous_scheduler.get('name'))
        self.trace.overlay(self.Param, self.override, runtime)
        if activation_key in explicit:
            self.trace.overlay(self.Param, {activation_key: explicit[activation_key]}, runtime, relevant_only=False)
        if phase_key in explicit:
            phases, phase_origin = explicit[phase_key], runtime
        self.trace.overlay(self.Param, {phase_key: phases}, phase_origin, relevant_only=False)
        if phases is not None:
            if budget_key in explicit:
                phase_budget, budget_origin = explicit[budget_key], runtime
            self.trace.overlay(self.Param, {budget_key: phase_budget}, budget_origin)
        for key in ('train.swa.epochs', 'train.swa.lr_ratio'):
            if key in explicit:
                self.trace.overlay(self.Param, {key: explicit[key]}, runtime, relevant_only=False)
            elif key in self.schedule_config.Param and key not in preserve:
                self.trace.overlay(self.Param, {key: self.schedule_config[key]}, schedule_origin, relevant_only=False)
        if requested_scheduler:
            self.trace.overlay(self.Param, {scheduler_key: requested_scheduler}, runtime,
                               relevant_only=False, replace=scheduler_key if replace_scheduler else None)
        return self

    def check_validity(self):
        self['model.labels'] = self.labels
        if not self.base_path:
            full_name = self.generate_model_full_name()
            self.base_path.with_full_name(full_name)
        else:
            full_name = self.base_path.full_name

        # check base_path is set correctly
        assert self.base_path, f"base_path is still not set after generating model full name {full_name}"
        assert self.base_path.module_type == self.module_type, f"module_type {self.module_type} is not the same as base_path.module_type {self.base_path.module_type}"
        assert self.base_path.model_module == self.model_module, f"model_module {self.model_module} is not the same as base_path.model_module {self.base_path.model_module}"

        # check short_test is set correctly
        if self.should_be_short_test and not self.short_test:
            self.logger.alert1("Should be at server or short_test, but short_test is False now!" , vb = 1)

        if self.module_type == 'linear':
            if self.model_module != 'linear' or (self.start_with_none and not self.schedule_name):
                raise ValueError('Use a linear schedule, not an ad-hoc module configuration')
            self['model.name'] = schedule_stem(self.schedule_name) if self.schedule_name else self.base_path.model_clean_name
            source = ScheduleConfig.find_path(self.base_path, self.schedule_name)
            if source is None or not source.is_relative_to(PATH.sched_linear):
                raise ValueError('Linear models require a defining configs/schedule/linear schedule')
            if self.input_type != 'final':
                raise ValueError('Linear models require input.type=final')
        if self.input_final_types:
            if len(set(self.input_final_types)) != len(self.input_final_types):
                raise ValueError('Duplicate final inputs; combine their weights instead')
            from src.res.model.runtime.final_source import FinalSource, final_weights
            for reference in self.input_final_types:
                FinalSource.parse(reference)
            final_weights(self.input_final_weights, len(self.input_final_types))
            if self.input_final_precursor not in ('none', 'normal', 'percentile'):
                raise ValueError('input.final.precursor must be none, normal or percentile')
            for key in self.input_final_types:
                if self.seq_lens[key] != 1 or self.seq_steps[key] != 1:
                    raise ValueError('Final inputs require sequence length and step 1')
        elif self.input_type == 'final':
            raise ValueError('input.final.types must not be empty')

        self.check_phase_config()

        # check sample_method is set correctly
        if self.label_normalization not in ('raw', 'standardize', 'standardize_first'):
            raise ValueError('train.label_normalization must be raw, standardize or standardize_first')
        if self.model_module == 'astgnn':
            self.check_astgnn_config()
        elif self.model_module == 'astgnn_base':
            self.check_astgnn_base_config()
        elif self.model_module == 'master':
            self.check_master_config()
        elif self.model_module in ('stock_jepa', 'stock_jepa_full'):
            self.check_stock_jepa_config()
        nn_category = AlgoModule.nn_category(self.model_module)
        
        if nn_category == "vae":
            assert self.sample_method == "sequential", self.sample_method

        # check nn_datatype is set correctly
        nn_datatype = AlgoModule.nn_datatype(self.model_module)
        if nn_datatype:
            self.input_data_types = nn_datatype

        # Validate SWA before non-neural configurations normalize their submodel list.
        if 'swa' in self.submodels:
            if (self.module_type != 'nn' or self.boost_head or nn_category == 'tra'
                    or self.trainer_optimizer['name'] not in ('Adam', 'AdamW', 'SGD')):
                raise ValueError('swa requires a stateless NN and an Adam, AdamW or SGD optimizer')
            _ = self.swa_settings

        if self.module_type != "nn" or self.boost_head:
            self["model.submodels"] = ["best"]
        if "best" not in self.submodels:
            self.submodels.insert(0, "best")

        # check input_type is set correctly
        if self.input_type != "data" or self.module_type != "nn":
            assert self.sample_method == "sequential", self.sample_method
        if self.module_type == "factor":
            self["input.type"] = "factor"
            self["input.factor.types"] = []
            self["input.sequence.lens"] = self["input.sequence.lens"] | {"factor": 1}

        # check missing required keys
        missing_required_keys = np.setdiff1d(list(self.REQUIRED_CONFIG_PARAM.keys()), list(self.Param.keys())).tolist()
        if missing_required_keys:
            self.logger.error(f"{missing_required_keys} are required but not in config files")
            raise ValueError(f"{missing_required_keys} are required but not in config files")

        redundant_keys = np.setdiff1d(list(self.Param.keys()), list(self.REQUIRED_CONFIG_PARAM.keys()) + list(self.OPTIONAL_CONFIG_PARAM.keys())).tolist()
        if redundant_keys:
            self.logger.alert1(f"{redundant_keys} in config files are not in default config params" , vb = 1)

        return self

    def check_phase_config(self) -> None:
        """Validate the effective plan before constructing the training callbacks."""
        phases = self.Param.get('train.phases')
        if phases is None:
            # Keep the semantic configuration and fingerprint of ordinary runs unchanged.
            self.Param.flattened.pop('train.phases', None)
            if 'PhaseController' in self.callbackes:
                raise ValueError('PhaseController requires train.phases')
            return
        validate_phase_plan(phases)
        if self.module_type != 'nn' or self.boost_head:
            raise ValueError('train.phases requires a neural network without a boost head')
        if (uses_global2top(self.special, self.model_module, self.model_clean_name)
                or any(name in self.callbackes for name in ('SpecificCB_Global2Top', 'Global2Top'))
                or 'global2top' in (self['train.criterion.loss'] or {})
                or 'global2top' in (self['train.criterion.accuracy'] or {})):
            raise ValueError('train.phases cannot be combined with Global2Top')
        if self.callbackes.count('PhaseController') > 1:
            raise ValueError('train.phases supports only one PhaseController')
        if type(self['train.max_epoch']) is not int or self.max_epoch < 1:
            raise ValueError('train.phases requires a positive integer train.max_epoch')
        if sum(phase['max_epochs'] for phase in phases) > self.max_epoch:
            raise ValueError('The sum of train.phases max_epochs exceeds train.max_epoch')
        if self.short_test and not self.using_saved_model_params and 'train.max_epoch' not in get_config_dict(self.override):
            short_limit = self.Param.get('conditional.short_test.train.max_epoch', self.max_epoch)
            self['train.max_epoch'] = min(self.max_epoch, short_limit)
            self['train.phases'] = limit_phase_budget(phases, self.max_epoch)

    def check_astgnn_config(self):
        """A stock graph requires one complete date and two forward return targets."""
        if self.sample_method != 'sequential':
            raise ValueError('astgnn requires sequential sampling of complete daily cross sections')
        if len(self.labels) != 2:
            raise ValueError('astgnn requires two labels: alpha fit return and joint R² return')
        horizons = []
        for label in self.labels:
            horizon = LabelSpec.parse(label).horizon
            if horizon is None:
                raise ValueError(f'Cannot validate astgnn label horizon: {label}')
            horizons.append(sum(horizon))
        if self.skip_horizon <= max(horizons):
            raise ValueError('astgnn train.skip_horizon must be strictly greater than max(label lag + days)')

    def check_astgnn_base_config(self) -> None:
        """A common-return target uses one complete date and signal-date risk exposures."""
        if self.sample_method != 'sequential':
            raise ValueError('astgnn_base requires sequential sampling of complete daily cross sections')
        if self.input_type != 'data' or sorted(self.input_data_types) != ['day', 'indus', 'style']:
            raise ValueError('astgnn_base requires daily market, industry and style inputs')
        lens, steps = self.seq_lens, self.seq_steps
        if lens['indus'] != 1 or lens['day'] != lens['style'] or steps['day'] != steps['style']:
            raise ValueError('astgnn_base requires matched day/style histories and one signal-date industry row')
        if len(self.labels) != 1:
            raise ValueError('astgnn_base expects one total-return label')
        horizon = LabelSpec.parse(self.labels[0]).horizon
        if horizon is None:
            raise ValueError(f'Cannot validate astgnn_base label horizon: {self.labels[0]}')
        if self.skip_horizon <= sum(horizon) or self['train.dataloader.purge_horizon'] < sum(horizon):
            raise ValueError('astgnn_base requires the entire forward return to precede validation and testing')

    def check_master_config(self) -> None:
        """Protect the as-of universe and the units of the rolling day features."""
        if self.sample_method != 'sequential':
            raise ValueError('MASTER requires sequential single-date batches')
        key = next((k for k in ('alpha158', 'dayohlcv') if k in self.input_data_types), 'day')
        if (self.input_type != 'data' or sorted(self.input_data_types) != [key, 'market63']
                or self.seq_lens['market63'] != 1 or self.seq_steps != {key: 1, 'market63': 1}
                or any(self.input_data_prenorm.get(key, {}).values())):
            raise ValueError('MASTER requires unnormalized daily bars and one signal-date market63 row')
        if key != 'day' and self.input_verify_x_max_nan_ratio != 0:
            raise ValueError('MASTER Alpha features require complete daily price and volume windows')
        horizon = LabelSpec.parse(self.labels[0]).horizon if len(self.labels) == 1 else None
        if (horizon is None or self.skip_horizon <= sum(horizon)
                or self['train.dataloader.purge_horizon'] < sum(horizon)):
            raise ValueError('MASTER requires one dated return ending before validation and testing')
        if self.label_normalization != 'standardize_first' or self.criterion_loss != {'mse': {}}:
            raise ValueError('MASTER uses standardize_first and MSE on observed returns only')

    def check_stock_jepa_config(self) -> None:
        """Keep return labels and the training-only future path inside the fit split."""
        if self.model_module == 'stock_jepa_full':
            from src.data.preprocess.jepa_full import HISTORY_DAYS, FUTURE_DAYS
            if [p['name'] for p in self.training_phases] != ['representation', 'readout']:
                raise ValueError('stock_jepa_full requires representation followed by readout')
            if self.label_normalization != 'standardize_first' or self.criterion_loss != {'mse': {}}:
                raise ValueError('stock_jepa_full requires standardize_first and MSE on observed labels')
        else:
            from src.data.preprocess.jepa import HISTORY_DAYS, FUTURE_DAYS

        if self.sample_method != 'sequential':
            raise ValueError('stock_jepa requires sequential single-date batches')
        if (self.input_type != 'data' or self.input_data_types != ['day']
                or self.seq_lens != {'day': HISTORY_DAYS} or self.seq_steps != {'day': 1}
                or any(self.input_data_prenorm.get('day', {}).values())):
            raise ValueError(f'stock_jepa requires {HISTORY_DAYS} raw daily rows without prenorm')
        horizon = LabelSpec.parse(self.labels[0]).horizon if len(self.labels) == 1 else None
        if horizon is None:
            raise ValueError('stock_jepa requires one dated return label')
        span = max(FUTURE_DAYS, sum(horizon))
        if self.skip_horizon <= span or self['train.dataloader.purge_horizon'] < span:
            raise ValueError('stock_jepa requires the entire future path to precede validation and testing')
        if self.transfer_training:
            raise ValueError('stock_jepa requires fresh fits to keep the EMA teacher paired with the encoder')

    def generate_model_full_name(self):
        if self.module_type == 'linear':
            name = self["model.name"]
            if not name:
                raise ValueError('Linear models require a schedule name')
            full_name = f'linear@{name}'
        elif is_null_module_type(self.module_type):
            full_name = self.full_module_name
        else:
            model_name = str(self["model.name"]) if self["model.name"] else self.generate_valid_model_name()
            full_name = f"{self.full_module_name}@{model_name}"
        if self.short_test:
            full_name = f"st@{full_name}"
        return full_name

    def generate_valid_model_name(self):
        mod_str = self.model_module.removeprefix(f"{self.module_type}@")
        head_str = "boost" if self.boost_head else None
        if self.input_type == "data":
            data_str = "_".join(self.input_data_types)
        else:
            data_str = self.input_type
        model_name = "_".join([s for s in [mod_str, head_str, data_str] if s])
        if schedule_matches(model_name):
            model_name = f'{model_name}.{random.randint(1, 99):02d}'
        return model_name

    def generate_algo_config(self):
        algo_config = AlgoConfig(
            self.base_path,
            start_with_none=self.start_with_none,
            module=self.model_module,
            boost_head=self.boost_head,
            short_test=self.short_test,
            schedule_config=self.schedule_config,
            override={k: v for k, v in self.override.items() if k not in self.Param.keys()},
            indent=self.indent, vb_level=self.vb_level,
        ).expand()
        # reversely update specific params in model_param to self.Param
        self.trace.overlay(self.Param, dict(algo_config.Param), ConfigOrigin('algorithm_config'))
        for key in self.Param.keys() & algo_config.Param.keys():
            self.trace.origins[key] = algo_config.trace.origin(key)
        return algo_config

    @property
    def base_path(self) -> ModelPath:
        return self.cached_properties.get('base_path')

    @base_path.setter
    def base_path(self, value: ModelPath):
        self.cached_properties.set('base_path' , value)

    @property
    def module_type(self):
        return self.full_module_name.split("@")[0]

    @property
    def model_module(self):
        return self.full_module_name.split("@")[1]

    @model_module.setter
    def model_module(self, value: str):
        self["model.module"] = value.lower()
        self.cached_properties.set('full_module_name' , None)

    @property
    def full_module_name(self) -> str:
        """get module_type@model_module out of model configs"""
        if not self.cached_properties.has('full_module_name') or self.cached_properties.get('full_module_name') is None:
            mod_str = str(self["model.module"]).lower().replace(" ", "").replace("/", "@")
            module_type = model_module_type(mod_str)
            if mod_str.startswith(f"{module_type}@"):
                model_module = mod_str.removeprefix(f"{module_type}@")
            elif mod_str == module_type:
                model_module = self[f"model.module.{module_type}"]
                assert model_module, f"model.module.{module_type} is empty!"
            else:
                model_module = mod_str
            assert model_module, f"model_module is empty after parsing for {mod_str}"
            assert "@" not in model_module, f"model_module {model_module} contains @"
            self.cached_properties.set('full_module_name' , f"{module_type}@{model_module}")
        return self.cached_properties.get('full_module_name')

    @property
    def model_name(self) -> str:
        return self.base_path.model_name

    @property
    def model_clean_name(self) -> str:
        return self.base_path.model_clean_name

    @property
    def should_be_short_test(self):
        return not MACHINE.cuda_server

    @property
    def nn_category(self) -> str | None:
        return AlgoModule.nn_category(self.model_module)

    @property
    def special(self) -> dict[str , bool]:
        return self.Param.get("model.special" , {})

    @property
    def short_test(self) -> bool:
        return self.base_path.is_short_test if self.base_path else bool(self["env.short_test"])

    @short_test.setter
    def short_test(self, value: bool):
        self["env.short_test"] = value

    @property
    def random_seed(self) -> int | Any:
        return self["env.random_seed"]

    @property
    def mem_storage(self) -> bool:
        return bool(self["env.mem_storage"])

    @property
    def precision(self) -> Any:
        prec = self["env.precision"]
        return getattr(torch, prec) if isinstance(prec, str) else prec

    @property
    def beg_date(self) -> int:
        return int(self["model.beg_date"])

    @property
    def end_date(self) -> int:
        return int(self["model.end_date"])

    @property
    def labels(self) -> list[str]:
        return [spec.name for spec in parse_labels(self["model.labels"])]

    @property
    def swa_settings(self) -> tuple[int, float]:
        epochs = self.Param.get('train.swa.epochs', 5)
        ratio = self.Param.get('train.swa.lr_ratio', 0.05)
        if type(epochs) is not int or epochs < 1:
            raise ValueError('train.swa.epochs must be a positive integer')
        if type(ratio) not in (int, float) or not 0 < ratio <= 1:
            raise ValueError('train.swa.lr_ratio must be in (0, 1]')
        return epochs, float(ratio)

    @property
    def submodels(self) -> list[str]:
        return self["model.submodels"]

    @property
    def input_type(self) -> InputType:
        assert self["input.type"] in get_args(InputType), self["input.type"]
        return self["input.type"]

    @property
    def input_filter_secid(self) -> str | None:
        return self["input.filter.secid"]

    @property
    def input_filter_date(self) -> str | None:
        return self["input.filter.date"]

    @property
    def input_data_types(self) -> list[str]:
        if self.input_type == "data" or (self.input_type == "combo" and "data" in self["input.combo.types"]):
            return self.unwrap_inputs(self["input.data.types"])
        else:
            return []

    @input_data_types.setter
    def input_data_types(self, value: list[str] | str):
        self["input.data.types"] = value

    @property
    def input_data_prenorm(self) -> dict[str, Any]:
        return self["input.data.prenorm"]

    @property
    def input_verify_x_max_nan_ratio(self) -> float:
        """Max NaN ratio in the x lookback window; 0 keeps NN require_all semantics."""
        if 'input.verify.x.max_nan_ratio' not in self.Param:
            return 0.0
        val = self["input.verify.x.max_nan_ratio"]
        return 0.0 if val is None else float(val)

    @property
    def input_verify_x_autofill(self) -> dict[str, Any]:
        """Kwargs for ``DataBlock.autofill`` when ``max_nan_ratio > 0``."""
        if 'input.verify.x.autofill' not in self.Param:
            return {'vol_feat': 0 , 'vol_price': 'forward' , 'vol_other': 'forward'}
        val = self["input.verify.x.autofill"]
        if not val:
            return {'vol_feat': 0 , 'vol_price': 'forward' , 'vol_other': 'forward'}
        return dict(val)

    @property
    def input_hidden_include_pred(self) -> bool:
        """Append checkpoint-specific predictions to each hidden input block."""
        return bool(self.Param.get('input.special.hidden.include_pred', True))

    @property
    def input_hidden_types(self) -> list[str]:
        if self.input_type == "hidden" or (self.input_type == "combo" and "hidden" in self["input.combo.types"]):
            return self.unwrap_inputs(self["input.hidden.types"])
        else:
            return []

    @property
    def input_final_types(self) -> list[str]:
        if self.input_type == 'final' or (self.input_type == 'combo' and 'final' in self['input.combo.types']):
            return self.unwrap_inputs(self['input.final.types'] or [])
        return []

    @property
    def input_final_precursor(self) -> str:
        return str(self['input.final.precursor'] or 'none').lower()

    @property
    def input_final_weights(self):
        return self['input.final.weights']

    @property
    def input_final_refresh(self) -> bool:
        return bool(self['input.final.refresh'])

    @property
    def input_factor_types(self) -> list[str]:
        if self.input_type == "factor" or (self.input_type == "combo" and "factor" in self["input.combo.types"]):
            return self.unwrap_inputs(self["input.factor.types"])
        else:
            return []

    @classmethod
    def unwrap_inputs(cls , factors: list | dict | str) -> list[str]:
        if isinstance(factors, str):
            return factors.strip().split("+")
        else:
            if isinstance(factors, dict):
                factors_lists = [cls.unwrap_inputs(f) for f in factors.values()]
            elif isinstance(factors, list):
                factors_lists = [cls.unwrap_inputs(f) for f in factors]
            else:
                raise ValueError(f"Invalid factors type: {type(factors)}")
            return [f for facs in factors_lists for f in facs]

    @property
    def input_factor_names(self) -> list[str]:
        return [self.model_module] if self.module_type == "factor" else []

    @property
    def input_combo_types(self) -> dict[str, list[str]]:
        input_combos = self["input.combo.types"]
        if self.input_type == "combo" and not input_combos:
            raise ValueError("input.combo.types is empty when input_type is combo")
        combos = {k: v for k, v in self.input_keys_all.items() if k in input_combos}
        return combos

    @property
    def input_keys_all(self) -> dict[str, list[str]]:
        return {
            "data": self.input_data_types,
            "factor": self.input_factor_types,
            "hidden": self.input_hidden_types,
            "final": self.input_final_types,
        }

    @property
    def input_keys_subkeys(self) -> dict[str, dict[str, str]]:
        return {
            "data": {tp: "." for tp in self.input_data_types},
            "factor": {tp: "." for tp in self.input_factor_types},
            "hidden": {tp: "." for tp in self.input_hidden_types},
            "final": {tp: "." for tp in self.input_final_types},
        }

    @property
    def window(self) -> int:
        tw = self["model.window"]
        tw = max(int(tw) if tw is not None else 0, 0)
        return tw if tw > 0 else int(self[f"model.window.{self.module_type}"])

    @property
    def interval(self) -> int:
        itv = self["model.interval"]
        itv = max(int(itv) if itv is not None else 0, 0)
        if itv > 0:
            return itv
        else:
            return int(self[f"model.interval.{self.module_type}"])

    @property
    def boost_head(self):
        use_boost_head = bool(self["model.module.nn.boost_head"])
        if use_boost_head:
            return self["model.module.nn.boost_head.boost"]
        else:
            return ""

    @property
    def boost_optuna(self) -> bool:
        return bool(self["model.module.boost.optuna"])

    @property
    def boost_optuna_trials(self) -> int:
        if self["model.module.boost.optuna.trials"]:
            return int(self["model.module.boost.optuna.trials"])
        else:
            from src.res.algo.boost.booster.optuna import OptunaBoostModel
            return OptunaBoostModel.DEFAULT_N_TRIALS

    @property
    def seq_lens(self) -> dict[str, int]:
        slens = dict(self["input.sequence.lens"])
        lens = {
            key: slens.get(key, slens.get(itp, 1))
            for itp, keys in self.input_keys_all.items()
            for key in keys
        }
        if self.module_type == "factor":
            lens["factor"] = 1
        return lens

    @property
    def seq_steps(self) -> dict[str, int]:
        ssteps = dict(self["input.sequence.steps"])
        steps = {
            key: ssteps.get(key, ssteps.get(itp, 1))
            for itp, keys in self.input_keys_all.items()
            for key in keys
        }
        if self.module_type == "factor":
            steps["factor"] = 1
        return steps

    @property
    def fitting_step(self) -> int:
        return int(self["train.fitting_step"])

    @property
    def train_ratio(self) -> float:
        # valid ratio is 1 - train_ratio
        return float(self["train.dataloader.train_ratio"])

    @property
    def sample_method(self) -> SampleMethod:
        return self["train.dataloader.sample_method"]

    @property
    def label_normalization(self) -> str:
        return str(self.Param.get('train.label_normalization', 'standardize'))

    @property
    def shuffle_option(self) -> ShuffleOption:
        return self["train.dataloader.shuffle_option"]

    @property
    def batch_size(self) -> int:
        return int(self["train.batch_size"])

    @property
    def max_epoch(self) -> int:
        return int(self["train.max_epoch"])

    @property
    def training_phases(self) -> list[PhaseOptions]:
        return self.Param.get('train.phases', [])

    @property
    def skip_horizon(self) -> int:
        return int(self["train.skip_horizon"])

    @property
    def transfer_training(self) -> bool:
        return self["train.trainer.transfer"]

    @property
    def criterion_loss(self) -> dict[str, dict[str, Any]]:
        kwargs : dict[str, dict[str, Any]] = self["train.criterion.loss"]
        assert len(kwargs) > 0, f"{kwargs} should be not empty"
        for k, v in kwargs.items():
            if v is None:
                kwargs[k] = {}
        return {k: v for k, v in kwargs.items() if v.get('lamb' , 1.0) != 0}

    @property
    def criterion_accuracy(self) -> dict[str, dict[str, Any]]:
        kwargs = self["train.criterion.accuracy"]
        assert len(kwargs) > 0, f"{kwargs} should be not empty"
        return kwargs

    @property
    def criterion_multilosses(self) -> dict[str, dict[str, Any]]:
        kwargs = self.Param.get("train.criterion.multilosses", {})
        if kwargs:
            assert "name" in kwargs, f"{kwargs} has no name"
            assert "params" in kwargs, f"{kwargs} has no params"
            assert kwargs["name"] in ["ewa", "hybrid", "dwa", "ruw", "gls", "rws"], f"{kwargs['name']} must be one of ewa, hybrid, dwa, ruw, gls, rws"
            kwargs = {"name": kwargs["name"],"params": kwargs["params"][kwargs["name"]]}
        return kwargs

    @property
    def boost_param(self) -> dict[str, Any]:
        return self.Param.get("train.boost.param", {})

    @property
    def boost_weight(self) -> dict[str, Any]:
        return self.Param.get("train.boost.weight", {})

    @property
    def boost_valid_metric(self) -> dict[str, Any]:
        return self.Param.get("train.boost.valid_metric", {})

    @property
    def train_boost(self) -> dict[str, Any]:
        """Boost training config: ``param``, ``weight``, ``valid_metric`` groups."""
        return {
            "param": self.boost_param,
            "weight": self.boost_weight,
            "valid_metric": self.boost_valid_metric,
        }

    @property
    def trainer_optimizer(self) -> dict[str, Any]:
        return self["train.trainer.optimizer"]

    @property
    def trainer_scheduler(self) -> dict[str, Any]:
        return self["train.trainer.scheduler"]

    @property
    def trainer_learn_rate(self) -> dict[str, Any]:
        return self["train.trainer.learn_rate"]

    @property
    def trainer_gradient_clip_value(self) -> float | None:
        return self["train.trainer.gradient.clip_value"]

    @property
    def factor_calculator(self) -> type[FactorCalculator]:
        assert self.module_type == "factor", (
            f"{self.module_type} is not a factor module"
        )
        from src.res.factor.calculator import StockFactorHierarchy

        return StockFactorHierarchy.get_factor(self.input_factor_names[0])

    @property
    def callbackes(self) -> list[str]:
        return self["train.callbacks"]

    @property
    def callback_kwargs(self) -> dict[str, dict]:
        return {k.replace("callbacks.", ""): v for k, v in self.Param.items() if k.startswith("callbacks.")}

    @property
    def try_cuda(self) -> bool:
        return self.module_type == "nn"

    @property
    def gc_collect_each_model(self) -> bool:
        return self.module_type == "nn"

class AlgoConfig(Base.BoundLogger , Base.CacheProps):
    def __init__(
        self,
        base_path: ModelPath | Base.strPath | None,
        start_with_none: bool ,
        *,
        override: dict[str, Any] | None = None,
        module: str | None = None,
        boost_head: bool | str = False,
        short_test: bool | None = None,
        schedule_config: ScheduleConfig | None = None,
        indent: int = 1 , vb_level: Base.lit.VerbosityLevel = 2,
        **kwargs,
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.base_path = ModelPath(base_path)
        self.start_with_none = start_with_none
        self.model_module = module
        self.boost_head = boost_head
        self.short_test = short_test
        self.schedule_config = schedule_config or ScheduleConfig()
        self.override = (override or {}) | kwargs
        self.load_params()
        self.override_params()
        self.check_validity()

    def __repr__(self):
        return f"{self.__class__.__name__}(model_name={self.model_name})"

    def load_params(self):
        path = None
        layer = 'algorithm_defaults'
        if not self.base_path.is_null_model and self.module_type != 'linear':
            saved = (self.base_path.conf_file(f'algo.{self.model_module}')
                     if self.base_path and not self.start_with_none else None)
            if saved is not None and saved.exists():
                path, layer = saved, 'saved_algorithm'
            else:
                path, layer = self.source_conf_file(), 'current_algorithm'
        self.Param = get_config_dict(path)
        self.trace = ConfigTrace(self.Param, ConfigOrigin.from_file(layer, path))
        self.saved_algorithm_keys = set(self.Param.keys()) if layer == 'saved_algorithm' else set()
        return self

    def source_conf_file(self) -> Path:
        path = PATH.conf.joinpath("algo", self.module_type, f"{self.model_module}.yaml")
        default_path = path.with_stem(f"default")
        if not path.exists() and not default_path.exists():
            self.logger.error(f"{path} does not exist, and default.yaml does not exist either.")
        return path if path.exists() else default_path

    def override_params(self):
        # Schedule keys such as beta_into_pred are absent from the algo yaml.
        # relevant_only would drop them, so the true/false sweep never expands n_model.
        self.trace.overlay(self.Param, self.schedule_config.get(f'algo.{self.model_module}', {}),
                           self.schedule_config.origin, relevant_only=False, preserve=self.saved_algorithm_keys)
        self.trace.overlay(self.Param, self.override, ConfigOrigin('runtime_override'))
        return self

    def check_validity(self):
        if is_null_module_type(self.module_type) or self.module_type == 'linear':
            self.n_model = 1
        else:
            lens = [len(v) for v in self.Param.values() if isinstance(v, (list, tuple))]
            self.n_model = max(lens) if lens else 1
            if self.short_test:
                self.n_model = min(1, self.n_model)
            assert self.n_model <= 5, self.n_model

        if self.model_module == "tra":
            assert "hist_loss_seq_len" in self.Param, f"{self.Param} has no hist_loss_seq_len"
            assert "hist_loss_horizon" in self.Param, f"{self.Param} has no hist_loss_horizon"

        if self.boost_head:
            self.boost_head_config = AlgoConfig(
                self.base_path,
                start_with_none=self.start_with_none,
                module=self.boost_head,
                boost_head=False,
                schedule_config=self.schedule_config,
                override=self.override,
            )
        else:
            self.boost_head_config = None
        return self

    def expand(self):
        self.params: list[dict[str, Any]] = []

        for mm in range(self.n_model):
            par = {
                key: value[mm % len(value)] if isinstance(value, (list, tuple)) else value
                for key, value in self.Param.items()
            }
            self.params.append(par)

        if self.boost_head_config:
            self.boost_head_config.expand()
        return self

    def update_param_dict(
        self, param: dict[str, Any], key: str, value: Any, delist=True, overwrite=False
    ):
        if key in param.keys() and not overwrite:
            return
        if delist and isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if value is not None:
            param[key] = value

    def update_data_param(self, x_data: dict, config: ModelConfig):
        """when x_data is known , use it to fill some params(seq_len , input_dim , inday_dim , etc.) of nn module"""
        if not x_data:
            return self

        keys = list(x_data.keys())
        input_dim = [x_data[mdt].shape[-1] for mdt in keys]
        inday_dim = [x_data[mdt].shape[-2] for mdt in keys]
        for param in self.params:
            self.update_param_dict(param, "input_dim", input_dim)
            self.update_param_dict(param, "inday_dim", inday_dim)
            if len(keys) == 1:
                value: int = (config.seq_lens | param.get("seqlens", {})).get(keys[0], 1)
                self.update_param_dict(param, "seq_len", value)
        return self

    @property
    def base_path(self) -> ModelPath:
        return self.cached_properties.get('base_path')

    @base_path.setter
    def base_path(self, value: ModelPath):
        self.cached_properties.set('base_path' , value)

    @property
    def model_name(self) -> str:
        return self.base_path.model_name

    @property
    def module_type(self):
        return model_module_type(self.model_module)

    @property
    def model_module(self):
        if model_module := self.cached_properties.query('model_module' , lambda: None):
            return model_module
        return self.base_path.model_module
        
    @model_module.setter
    def model_module(self, value: str | None):
        self.cached_properties.set('model_module' , value)

    @property
    def boost_head(self) -> str:
        return self.cached_properties.query('boost_head' , lambda: "")

    @boost_head.setter
    def boost_head(self, value: bool | str | None):
        if not value or self.module_type != "nn":
            self.cached_properties.set('boost_head' , "")
        else:
            value = "lgbm" if value is True else value
            assert AlgoModule.is_valid(value, "boost"), f"{value} is not a valid boost module"
            self.cached_properties.set('boost_head' , value)
            
    @property
    def max_num_output(self) -> int:
        return max(self.Param.get("num_output", [1]))

@dataclass
class ModelConfigOptions:
    start: int | None = None
    end: int | None = None
    stage: int = -1
    resume: int = -1
    selection: int = -1

class ModelConfig(BaseModelConfig):
    def __init__(
        self,
        base_path: ModelPath | Base.strPath | None = None, *,
        module: str | None = None, schedule_name: str | None = None, override=None,
        start: int | None = None, end: int | None = None, stage=-1, resume=-1, selection=-1,
        indent: int = 1 , vb_level: Base.lit.VerbosityLevel = 2,
        **kwargs,
    ):
        self.set_vb(vb_level , indent)
        self.lifecycle_repair = bool(kwargs.pop("lifecycle_repair", False))
        self.lifecycle_promotion = kwargs.pop('lifecycle_promotion', None)
        self.prepared_build = kwargs.pop('prepared_build', None)
        self.preserve_saved_config = bool(kwargs.pop('preserve_saved_config', False))
        from src.res.model.runtime.lifecycle import ModelLifecycle
        self.lifecycle_options = ModelLifecycle.training_options(
            kwargs.pop('training_mode', None), kwargs.pop('lifecycle_options', None))
        self.options = ModelConfigOptions(start, end, stage, resume, selection)
        self.model_config = BaseModelConfig(
            base_path, module=module, schedule_name=schedule_name, override=override,
            resume_saved_config=resume == 1, indent=indent , vb_level=vb_level, **kwargs)
        self.algo_config = self.model_config.generate_algo_config()
        if self.model_module == 'master':
            from src.res.algo.nn.model.master import MASTER
            for param in self.model_param:
                lens = self.seq_lens | param.get('seqlens', {})
                features = param.get('feature_set', 'daily')
                persisted = features == 'alpha158' and 'alpha158' in self.seq_lens
                history = MASTER.history_length(param['tokens'], param['weekly_tokens'], features, persisted=persisted)
                key = 'day' if features == 'daily' else 'dayohlcv'
                if persisted:
                    key = 'alpha158'
                if key not in self.seq_lens:
                    raise ValueError(f'MASTER {features} requires {key} + market63')
                if lens[key] != history or lens['market63'] != 1:
                    raise ValueError(f'MASTER requires {history} daily rows and one market63 row')
        if 'swa' in self.submodels and self.algo_config.max_num_output > 1:
            raise ValueError('swa continuation supports single-output objectives')
        assert self.base_path, self.base_path
        assert self.model_config.base_path is self.base_path, \
            f"{self.model_config.base_path} != {self.base_path}"
        assert self.algo_config.base_path is self.algo_config.base_path, \
            f"{self.algo_config.base_path} != {self.algo_config.base_path}"
        
    def __repr__(self):
        return f"{self.__class__.__name__}(base_path={self.base_path})"

    @property
    def device(self) -> Device:
        return self.cached_properties.query(
            'device', lambda: Device(try_cuda=self.try_cuda, policy='cuda_then_raise')
        )

    @device.setter
    def device(self, value: Device) -> None:
        self.cached_properties.set('device', value)

    def apply_inference_device(self, stage: str) -> Device:
        """Replace ``device`` with the yaml policy for an inference stage (NN only)."""
        if self.try_cuda:
            self.device = Device.from_inference_stage(stage)
        return self.device

    @cached_property
    def value_dict(self) -> dict[str, Any]:
        return {}

    @property
    def schedule_config(self) -> ScheduleConfig:
        return self.model_config.schedule_config

    @property
    def boost_head_config(self) -> AlgoConfig | None:
        return self.algo_config.boost_head_config

    @classmethod
    def initialize(cls, base_path: ModelPath | Base.strPath | None, **kwargs):
        config = cls(base_path, **kwargs).start_model()
        return config

    def process_parser(self):
        """
        stage:
            [-1] , if nn / boost then choose stage, else just data + test
            [ 0] , data + fit + test
            [ 1] , data + fit
            [ 2] , data + test
        resume:
            [-1] , if not st and model_path(s) exists then choose
            [ 0] , no
            [ 1] , yes
        selection:
            [-1] , choose if optional
            [ 0] , raw model name unless fitting and not resuming
            [1,2,3,...] , choose by model_index if is_resuming
        """
        self.parser_stage(self.options.stage)
        self.parser_resume(self.options.resume)
        self.parser_select(self.options.selection)
        return self

    def start_model(self, *, before_prepare=None):
        self.start_time = datetime.now()
        self.process_parser()
        from src.res.model.runtime.hidden_source import check_retired

        check_retired(self.base_path, phase='setup')
        if 'fit' in self.queue_of_stages and MACHINE.cuda_server:
            from src.automation.scheduling.cuda_health import require_training_cuda
            require_training_cuda()
        if before_prepare is not None:
            before_prepare(self)
        from src.res.model.runtime.schedule_output import guard_model_source, saved_reference

        reference = self.model_config.schedule_name
        if reference is None and self.module_type == 'linear':
            reference = saved_reference(self.base_path) or self.base_path.model_clean_name
        with guard_model_source(self.base_path, reference) as source:
            return self._prepare_model(source)

    def _prepare_model(self, source: Path | None):
        from src.automation.scheduling.model_dependency_changes import dependency_change
        from src.shared.model_provenance import metadata_path, read_properties
        from src.res.model.runtime.lifecycle import ModelLifecycle
        from src.res.model.runtime.hidden_source import check_retired, hold_hidden_sources, resolve_hidden_sources

        model = self.base_path
        binding = metadata_path(model.base, 'hidden_sources.json')
        if self.prepared_build and not binding.is_file():
            raise ValueError('Prepared replacement is missing its hidden binding')
        if not self.input_hidden_types and not binding.is_file():
            saved = get_config_dict(model.conf_file('model'))
            if (saved.get('input.hidden.types') and
                    (saved.get('input.type') == 'hidden' or
                     (saved.get('input.type') == 'combo' and 'hidden' in saved.get('input.combo.types', [])))):
                raise ValueError('Saved hidden inputs cannot be removed from an existing model build')
            if model.base.is_dir() and model.module_type in ('nn', 'boost'):
                with ModelLifecycle(model.base).lock(existing_only=True):
                    check_retired(model, phase='setup')
                    return self._prepare_model_files(source)
            return self._prepare_model_files(source)
        mutation = nullcontext() if model.base.is_dir() else dependency_change(model.base)
        with mutation, ModelLifecycle(model.base).lock():
            has_outputs = (any(model.archive().glob('*/*/*/*.pt'))
                           or metadata_path(model.base, 'model_manifest.json').exists()
                           or metadata_path(model.base, 'evaluation_manifest.json').exists())
            identity = read_properties(metadata_path(model.base, 'property.jsonl')).get('build', {})
            if self.prepared_build and (identity.get('fingerprint') != self.prepared_build
                                        or has_outputs or not binding.is_file()):
                raise ValueError('Prepared hidden replacement no longer matches its empty target build')
            start_fit = 'fit' in self.queue_of_stages and not self.is_resuming
            fresh = start_fit and not has_outputs and not model.conf_file('model').exists()
            selected = resolve_hidden_sources(model, self.input_hidden_types, phase='setup', initial=fresh)
            if start_fit and has_outputs:
                raise ValueError('A fresh hidden training run requires a new downstream build directory')
            with hold_hidden_sources(model, selected, phase='setup'):
                prepared = self._prepare_model_files(source, hidden=selected)
                self.value_dict['setup_hidden_build'] = read_properties(
                    metadata_path(model.base, 'property.jsonl'))['build']['fingerprint']
                return prepared

    def _prepare_model_files(self, source: Path | None, *, hidden=None):
        from src.res.model.runtime.resume_validation import validate_resume
        from src.res.model.runtime.lifecycle import ModelLifecycle
        from src.res.model.runtime.hidden_source import persist_hidden_sources
        from src.res.model.runtime.model_identity import build_identity
        ModelLifecycle.validate_entry(self)
        if not self.lifecycle_repair:
            validate_resume(self)
        existed = self.base_path.base.exists()
        reset = hidden is None and "fit" in self.queue_of_stages and not self.is_resuming and existed
        from src.automation.scheduling.model_dependency_changes import dependency_change

        changing = (not existed or reset or not self.base_path.conf_file('model').is_file()
                    or (self.short_test or self.module_type == 'linear') and not self.preserve_saved_config)
        with dependency_change(self.base_path.base) if changing else nullcontext():
            if hidden is None and "fit" in self.queue_of_stages and not self.is_resuming:
                if self.base_path.base.exists():
                    if (not self.short_test and not self.base_path.is_null_model and self.base_path.is_resumable):
                        raise Exception(f"{self.model_name} resumable , re-train has to delete folder manually")
                    self.base_path.clear_model_path()
                    self.logger.alert1(f"{self.base_path} is cleared" , vb = 1)

            if self.module_type == 'linear':
                from src.res.model.runtime.linear_lifecycle import prepare_linear_run
                prepare_linear_run(self)
            if hidden is not None:
                build_identity(self.base_path.base, fresh=not self.base_path.conf_file('model').exists())
                persist_hidden_sources(self.base_path, hidden)
            before_lifecycle = self.Param.copy()
            ModelLifecycle.prepare(self)
            self.model_config.trace.normalize(before_lifecycle, self.Param, 'lifecycle_budget')
            if self.training_phases:
                # Quick exploration can lower max_epoch after saving the full training target.
                before_budget = self.Param.copy()
                self['train.phases'] = limit_phase_budget(self.training_phases, self.max_epoch)
                self.model_config.trace.normalize(before_budget, self.Param, 'runtime_phase_budget')
            self.base_path.mkdir(model_nums=self.model_num_list, exist_ok=True)
            if source is not None:
                from src.res.model.runtime.schedule_output import save_model_source
                save_model_source(self.base_path, source)
            if hidden is None:
                build_identity(self.base_path.base, fresh=not existed, reset=reset)
            dump_kwargs = {'overwrite': (self.short_test or self.module_type == 'linear') and not self.preserve_saved_config,
                           'vb_level': 'never'}
            ModelLifecycle.dump_training_config(self, dump_kwargs)
            self.schedule_config.Param.dump_yaml(self.base_path.conf_file("schedule") , **dump_kwargs)
            self.algo_config.Param.dump_yaml(self.base_path.conf_file(f"algo.{self.algo_config.model_module}") , **dump_kwargs)
            if self.boost_head_config:
                self.boost_head_config.Param.dump_yaml(self.base_path.conf_file(f"algo.{self.boost_head_config.model_module}") , **dump_kwargs)
        return self

    def effective_configuration(self) -> dict[str, Any]:
        """Return effective values with their sources for the run history."""
        model = self.model_config
        observed = model.trace.describe(dict(model.Param))
        defaults = ConfigTrace(model.OPTIONAL_CONFIG_PARAM, ConfigOrigin.from_file(
            'optional_default', PATH.conf / 'model' / 'default' / 'optional.yaml'))
        fallback = {key: value for key, value in model.OPTIONAL_CONFIG_PARAM.items() if key not in observed}
        groups: dict[str, Any] = {
            'model': defaults.describe(fallback) | observed,
            'algorithm': [self.algo_config.trace.describe(params, runtime_only='runtime_inputs')
                          for params in self.algo_config.params],
        }
        if self.schedule_config.origin.layer == 'generated_factor_sequence_schedule':
            schedule = self.schedule_config
            groups['schedule_inputs'] = {
                'declaration': str(schedule.source_path),
                'resolver': asdict(schedule.origin),
                'dataset_manifest': str(schedule.dataset_manifest) if schedule.dataset_manifest else None,
            }
        if self.boost_head_config is not None:
            groups['boost_head'] = [self.boost_head_config.trace.describe(params, runtime_only='runtime_inputs')
                                    for params in self.boost_head_config.params]
        return groups

    def set_value(self, key: str, value: Any):
        self.value_dict[key] = value

    @property
    def Param(self):
        return self.model_config.Param

    @property
    def base_path(self) -> ModelPath:
        return self.model_config.base_path

    @property
    def is_null_model(self) -> bool:
        return self.base_path.is_null_model

    @property
    def requires_fit(self) -> bool:
        return self.base_path.requires_fit

    @property
    def full_module_name(self):
        return self.model_config.full_module_name

    @property
    def model_name(self) -> str | Any:
        return self.model_config.model_name

    @property
    def model_param(self) -> list[dict[str, Any]]:
        return self.algo_config.params

    @property
    def model_num(self) -> int:
        return self.algo_config.n_model

    @property
    def short_test(self) -> bool:
        return self.base_path.is_short_test

    @property
    def model_num_list(self) -> list[int]:
        return list(range(self.algo_config.n_model))

    @property
    def boost_head_param(self) -> dict[str, Any]:
        assert self.algo_config.boost_head_config, "boost_head_config is not set"
        assert len(self.algo_config.boost_head_config.params) == 1, self.algo_config.boost_head_config.params
        return self.algo_config.boost_head_config.params[0]

    @property
    def beg_date(self) -> int:
        beg_date = self.model_config.beg_date
        if self.module_type == "factor":
            beg_date = max(beg_date, self.factor_calculator.get_min_date())
        if self.options.start is not None:
            beg_date = max(beg_date, self.options.start)
        return beg_date

    @property
    def end_date(self) -> int:
        end_date = self.model_config.end_date
        if self.non_production_end is not None:
            end_date = min(end_date, self.non_production_end)
        if self.module_type == "factor":
            end_date = min(end_date, self.factor_calculator.get_max_date())
        if self.options.end is not None:
            end_date = min(end_date, self.options.end)
        return end_date

    @cached_property
    def non_production_end(self) -> int | None:
        if self.module_type not in ('nn', 'boost') or self.is_null_model:
            return None
        from src.res.model.runtime.lifecycle import ModelLifecycle

        manager = ModelLifecycle(self.base_path.base)
        if manager.is_registered() or (self.lifecycle_promotion and manager.state.get('promotion_stage') == 'production'):
            return None
        return int(Const.Model.non_production_updates['end_date'])

    @property
    def manual_deletion_required(self) -> bool:
        return (
            not self.short_test
            and not self.is_resuming
            and not self.base_path.is_null_model
            and "fit" in self.queue_of_stages
            and self.base_path.base.exists()
        )


    @cached_property
    def resumed_max_pred_date(self) -> int:
        """
        Resumed maximum predicted date for resumed testing. if not set, will be 19000101.
        Before this date, the predictions will not be tested again, but the model might be loaded to test dates before this date.
        
        In scenario of resuming testing from last pred date, this date is min(last predicted date, date before min(missing pred dates)).
        In scenario of resuming testing from last model date, this date is max(predicted dates of all models before last model date).
        """
        return 19000101

    @cached_property
    def queue_of_stages(self) -> list[Base.lit.StageAll]:
        """stage queue for training"""
        return []

    @cached_property
    def is_resuming(self) -> bool:
        return False

    def log_operation(self, operation: str, sub_operation: str):
        assert operation in ["fit", "test"], f"operation {operation} is not valid"
        assert sub_operation in ["start", "end"], f"sub_operation {sub_operation} is not valid"
        other_info = f"is_resuming={self.is_resuming}"
        self.base_path.log_operation(f"{operation}_model >> {sub_operation} >> {other_info}")

    def set_config_environment(self, manual_seed=None) -> None:
        self.set_random_seed(manual_seed if manual_seed else self.random_seed)
        torch.set_default_dtype(self.precision)
        torch.backends.cuda.matmul.__setattr__("allow_tf32", self["env.allow_tf32"])  # = self.allow_tf32
        torch.autograd.anomaly_mode.set_detect_anomaly(self["env.detect_anomaly"])
        # os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    def update_data_param(self, x_data: dict) -> None:
        """
        when x_data is known , use it to fill some params(seq_len , input_dim , inday_dim , etc.) of nn module
        do it in whenever x_data is changed
        """
        if self.module_type == "nn" and x_data:
            self.algo_config.update_data_param(x_data, self)

    def weight_scheme(self, stage: str, no_weight=False) -> Base.lit.ConfigWeightScheme:
        if no_weight:
            return "equal"
        stage = "fit" if stage == "fit" else "test"
        weight_scheme = str(self.model_config.Param[f"train.criterion.weight"].get(stage, "equal"))
        assert weight_scheme in ["equal" , "top" , "polar"] , weight_scheme
        return cast(Base.lit.ConfigWeightScheme, weight_scheme)

    @staticmethod
    def set_random_seed(seed=None):
        if seed is None:
            return NotImplemented
        np.random.seed(seed)
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        os.environ["KMP_DUPLICATE_LIB_OK"] = ("True")  # 重复加载libiomp5md.dll https://zhuanlan.zhihu.com/p/655915099
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    @property
    def parse_vb(self) -> int:
        return Proj.vb.never if self.base_path.base.exists() else 0

    def parser_stage(self, value=-1):
        """
        parser stage queue
        value:
            -1: choose if optional
            0: fit + test
            1: fit only
            2: test only
        """
        assert value in [-1, 0, 1, 2], f"stage must be -1, 0, 1, or 2, got {value}"
        queue_of_stages: list[Base.lit.StageAll] = ["data", "fit", "test"]

        if value == -1:
            if self.base_path.requires_fit:
                msg = "--What stage would you want to run? 0: fit + test, 1: fit only , 2: test only"
                self.logger.note(msg , vb = self.parse_vb)
                value = int(input(f"[0, fit & test] , [1, fit only] , [2, test only]"))

        if not self.base_path.requires_fit:
            value = 2

        match value:
            case 0:
                queue_of_stages = ["data", "fit", "test"]
            case 1:
                queue_of_stages = ["data", "fit"]
            case 2:
                queue_of_stages = ["data", "test"]
            case _:
                raise ValueError(f"Invalid stage option: {value}")

        self.queue_of_stages = queue_of_stages
        msg = "--Process Queue : {:s}".format(" + ".join(map(lambda x: (x[0].upper() + x[1:]), queue_of_stages)))
        self.logger.note(msg , vb = self.parse_vb)

    def parser_resume(self, value=-1):
        """
        parser resume flag
        value:
            -1: choose if optional
            0: no
            1: yes
        """
        assert value in [-1, 0, 1], f"resume must be -1, 0, or 1, got {value}"
        if value == -1:
            if self.short_test or self.module_type == "linear":
                value = 0
            else:
                candidates = self.base_path.find_resumable_candidates()
                if candidates:
                    msg = f"Multiple model path of {self.model_clean_name} exists, input [0] to deny resuming , [1] to confirm resuming!"
                    self.logger.note(msg , vb = self.parse_vb)
                    value = int(input(f"[0, not resuming] , [1, resuming]"))
                else:
                    value = 0

        match value:
            case 0:
                is_resuming = False
            case 1:
                is_resuming = True
            case _:
                raise ValueError(f"Invalid resume option: {value}")

        self.is_resuming = is_resuming
        msg = f"Confirm Resume Training!" if is_resuming else "Start Training New!"
        self.logger.note(msg , vb = self.parse_vb)

    def parser_select(self, value=-1):
        """
        parse model_name selection if model_name dirs exists
        value:

        -1: choose if optional
            if short_test or null_model or no candidates:
                don't change the base_path
            elif fit is in queue_of_stages:
                -1: choose (if model_name dirs exists, ask to choose one)
                0: raw model_name dir if is_resuming , create a new model_name dir otherwise
                1,2,3,...: choose one by model_index, start from 1 (if not is_resuming , raise error)
            elif test only:
                -1: choose (if more than 1 model_name dirs exists, ask to choose one)
                0: try to use the raw model_name dir
                1,2,3,...: choose one by model_index
        0: don't change the base_path
        """
        if self.module_type == 'linear':
            if value not in (-1, 0):
                raise ValueError('Linear schedules do not have numbered experiment directories')
            return
        assert value in [-1, 0], f"initial selection must be -1 or 0, got {value}"
        candidates = self.base_path.find_resumable_candidates_indices(
            folder_not_exist="fit" in self.queue_of_stages and not self.is_resuming)
        if value == -1:
            if self.short_test or self.base_path.is_null_model:
                ...
            elif "fit" in self.queue_of_stages and not self.is_resuming:
                if self.base_path.model_name_index in candidates:
                    value = self.base_path.find_new_index(folder_not_exist=True)
                    msg = f"ModelPath {self.base_path} is resumable, will create a new ModelPath with index {value} to Train New!"
                    self.logger.note(msg , vb = self.parse_vb)
            else:
                if len(candidates) == 1:
                    value = candidates[0]
                else:
                    msg = f"Multiple ModelPath of {self.model_clean_name} exists, input number to choose!"
                    self.logger.note(msg , vb = self.parse_vb)
                    self.logger.note(f"Options include: {candidates}" , vb = self.parse_vb)
                    value = int(input(f"Which Model to Resume?"))
                    assert value in candidates, (f"value {value} is not in candidates_indices {candidates}")
        elif value == 0:
            if self.prepared_build:
                return
            if self.manual_deletion_required:
                value = self.base_path.find_new_index(folder_not_exist=True)
            else:
                value = -1

        assert value != 0, f"value {value} is not valid"
        
        if value > 0:
            old_base = self.base_path.relative_base
            self.base_path.with_new_index(value)
            new_base = self.base_path.relative_base
            if old_base != new_base:
                msg = f'ModelPath.base {old_base} is replaced by {new_base} due to resumability!'
                self.logger.alert2(msg)

        if self.manual_deletion_required:
            msg = f"{self.base_path} resumable but choose not to resume! You have to start a new training or manually delete the existing model_name dir!"
            self.logger.error(msg)
            raise Exception(f"{self.base_path} resumable but choose not to resume!")

    def _displayed_metric(self, kind: Literal["loss", "accuracy"]) -> str:
        """Show ``model specific`` when the NN class supplies the training hook.

        ``LossFunction`` / ``AccuracyFunction`` prefer ``net.loss`` / ``net.accuracy``
        over ``train.criterion.*``. The config print happens before the module
        is built, so the check is on the registered class.
        """
        from src.res.algo.nn.api import get_nn_module
        from src.res.model.runtime.metric.functions import AccuracyFunction, LossFunction

        names = LossFunction.SearchList if kind == "loss" else AccuracyFunction.SearchList
        fallback = self.criterion_loss if kind == "loss" else self.criterion_accuracy
        try:
            module_cls = get_nn_module(self.model_module)
        except KeyError:
            return f"{fallback}"
        if any(callable(getattr(module_cls, name, None)) for name in names):
            return "model specific"
        return f"{fallback}"

    def print_out(self, color: str | None = None, vb_level: Base.lit.VerbosityLevel = 2, min_key_len: int = -1):
        info_strs: list[tuple[int, str, str]] = []  # indent , key , value

        info_strs.append((0, "Module", f"{self.full_module_name}"))
        info_strs.append((0, "Model Name", self.model_name))
        if self.base_path.is_null_model:
            info_strs.append((0, "Labels", f"{self.labels}"))
            info_strs.append((0, "Period", f"{self.beg_date} ~ {self.end_date}"))
        else:
            if self.module_type == "boost":
                if self.boost_param.get('objective'):
                    info_strs.append((0, "Boost Objective", f"{self.boost_param['objective']}"))
                if self.boost_weight:
                    info_strs.append((0, "Boost Weight", ""))
                    for k, v in self.boost_weight.items():
                        info_strs.append((1, k, f"{v}"))
                if self.boost_valid_metric:
                    info_strs.append((0, "Boost Valid Metric", f"{self.boost_valid_metric['name']}"))
                if self.boost_optuna:
                    info_strs.append((0, "Boost Params", f"Optuna for {self.boost_optuna_trials} trials"))
                else:
                    info_strs.append((0, "Boost Params", ""))
                    for k, v in self.algo_config.Param.items():
                        info_strs.append((1, k, f"{v}"))
            else:
                if self.boost_head:
                    info_strs.append((0, "Use Boost Head", f"{self.boost_head}"))
                info_strs.append((0, "Model Params", ""))
                for k, v in self.algo_config.Param.items():
                    info_strs.append((1, k, f"{v}"))
            info_strs.append((0, "Model Num", f"{self.algo_config.n_model}"))
            info_strs.append((0, "Inputs", f"{self.input_type}"))
            if self.input_type == "data":
                info_strs.append((1, "Data Types", f"{self.input_data_types}"))
            elif self.input_type == "hidden":
                info_strs.append((1, "Hidden Models", f"{self.input_hidden_types}"))
            elif self.input_type == "final":
                info_strs.append((1, "Final Sources", ", ".join(self.input_final_types)))
                info_strs.append((1, "Final Precursor", self.input_final_precursor))
                info_strs.append((1, "Final Weights", self.input_final_weights))
            elif self.input_type == "factor":
                info_strs.append((1, "Factor Types", f"{self.input_factor_types}"))
                if self.input_factor_names:
                    info_strs.append((1, "Factor Names", f"{self.input_factor_names}"))
            elif self.input_type == "combo":
                info_strs.append((1, "Combo Types", f"{self.input_combo_types}"))
            if self.input_hidden_types:
                info_strs.append((1, "Hidden Include Pred", f"{self.input_hidden_include_pred}"))
            info_strs.append((0, "Labels", f"{self.labels}"))
            info_strs.append((0, "Period", f"{self.beg_date} ~ {self.end_date}"))
            info_strs.append((0, "Interval", f"{self.interval} days"))
            info_strs.append((0, "Window", f"{self.window} days"))
            if self.module_type == "nn":
                info_strs.append((0, "Loss", self._displayed_metric("loss")))
                info_strs.append((0, "Accuracy", self._displayed_metric("accuracy")))
            info_strs.append((0, "Sampling", f"{self.sample_method}"))
            info_strs.append((0, "Shuffling", f"{self.shuffle_option}"))
            info_strs.append((0, "Random Seed", f"{self.random_seed}"))
        info_strs.append((0, "Short Test", f"{self.short_test}"))
        info_strs.append((0, "Stage Queue", f"{self.queue_of_stages}"))
        info_strs.append((0, "Resuming", f"{self.is_resuming}"))
        if self.is_resuming:
            info_strs.append((1, "Resume Test", f"{Const.Model.resume_test}"))
            info_strs.append((1, "Resume Test Start", f"{Const.Model.resume_test_start}"))
            info_strs.append((1, "Resume Perf", f"{Const.Model.resume_factor_perf}"))
            info_strs.append((1, "Resume FMP", f"{Const.Model.resume_fmp}"))
            info_strs.append((1, "Resume Account", f"{Const.Model.resume_fmp_account}"))

        self.logger.stdout_pairs(
            info_strs,
            title="Train Config Initiated:",
            color=color,
            vb_level=vb_level,
            min_key_len=min_key_len,
        )
        return self
