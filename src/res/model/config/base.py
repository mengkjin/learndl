"""Resolve model parameters and expose typed settings before choosing an execution stage."""
from __future__ import annotations
import random
import numpy as np

from typing import Any , Literal , TypeAlias , get_args, TYPE_CHECKING

from src.shared.class_property import class_property
from src.proj import PATH, MACHINE, Base
from src.proj.env.schedules import schedule_matches, schedule_stem
from src.res.algo import AlgoModule
if TYPE_CHECKING:
    from src.res.factor.calculator import FactorCalculator

from src.res.model.bindings import factories
from src.res.model.config.phases import PhaseOptions
from src.res.model.config.status_logger import rename_status_callback
from . import validation
from .algorithm import AlgoConfig
from .parameter_input import default_parameters, get_config_dict
from .parameters import ConfigSourceOption, apply_model_overrides, load_model_params, select_model_params
from .provenance import ConfigOrigin, ConfigTrace
from .schedule import ScheduleConfig
from src.res.model.config.label_spec import parse_labels
from src.res.model.core.model_path import ModelPath
from src.res.model.identity.names import model_module_type, is_null_module_type

__all__ = ['InputType', 'SampleMethod', 'ShuffleOption', 'BaseModelConfig']

InputType : TypeAlias = Literal['data' , 'hidden' , 'factor' , 'final', 'combo']
SampleMethod : TypeAlias = Literal['sequential' , 'both_shuffle' , 'train_shuffle']
ShuffleOption : TypeAlias = Literal['static' , 'init' , 'epoch']


class BaseModelConfig(Base.BoundLogger , Base.CacheProps):
    CONFIG_LIST = ["env", "model", "input", "train", "callbacks", "conditional"]
    @class_property
    def REQUIRED_CONFIG_PARAM() -> Base.FlattenDict:
        return default_parameters(PATH.conf / 'model' / 'default' / 'required.yaml')

    @class_property
    def OPTIONAL_CONFIG_PARAM() -> Base.FlattenDict:
        return default_parameters(PATH.conf / 'model' / 'default' / 'optional.yaml')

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
        # The parameter loader initializes these fields before applying overrides.
        self.Param: Base.FlattenDict
        self.schedule_config: ScheduleConfig
        self.trace: ConfigTrace
        self.using_saved_model_params: bool
        self.saved_model_keys: set[str]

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
        return select_model_params(self, option)

    def load_params(self):
        load_model_params(self)
        return self

    def override_params(self):
        apply_model_overrides(self)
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
            from .final_source import FinalSourceSpec, final_weights
            for reference in self.input_final_types:
                FinalSourceSpec.parse(reference)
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
        elif self.model_module == 'ht_master':
            validation.check_ht_master_config(self)
        elif self.model_module in ('stock_jepa', 'stock_jepa_full', 'stock_jepa_rank', 'stock_jepa_v3'):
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
        validation.check_phase_config(self)

    def check_astgnn_config(self):
        """A stock graph requires one complete date and two forward return targets."""
        validation.check_astgnn_config(self)

    def check_astgnn_base_config(self) -> None:
        """A common-return target uses one complete date and signal-date risk exposures."""
        validation.check_astgnn_base_config(self)

    def check_master_config(self) -> None:
        """Protect the as-of universe and the units of the rolling day features."""
        validation.check_master_config(self)

    def check_stock_jepa_config(self) -> None:
        """Keep return labels and the training-only future path inside the fit split."""
        validation.check_stock_jepa_config(self)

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
        import torch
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
            from src.res.algo.boost.defaults import DEFAULT_N_TRIALS
            return DEFAULT_N_TRIALS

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
        return factories.components.factor(self.input_factor_names[0])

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
