"""Load, apply and expand a model's algorithm settings and optional boost head."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.proj import PATH, Base
from src.res.algo import AlgoModule
from src.res.model.core.model_path import ModelPath
from src.res.model.identity.names import is_null_module_type, model_module_type

from .parameter_input import get_config_dict
from .provenance import ConfigOrigin, ConfigTrace
from .schedule import ScheduleConfig

if TYPE_CHECKING:
    from .config import ModelConfig

__all__ = ['AlgoConfig']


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
        return model_module_type(self.model_module, lookup_factor=not self.base_path.requires_fit)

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
