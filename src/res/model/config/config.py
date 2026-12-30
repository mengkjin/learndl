"""Configure model training, inference and recovery."""
from __future__ import annotations
import os, random
import numpy as np

from dataclasses import asdict, dataclass
from datetime import datetime
from functools import cached_property
from typing import Any , cast , TYPE_CHECKING

from src.proj import PATH, Proj , Base
if TYPE_CHECKING:
    from src.proj.util.functional.device import Device

from src.res.model.bindings import factories
from .training_options import training_options
from . import validation
from .base import BaseModelConfig
from .algorithm import AlgoConfig
from .provenance import ConfigOrigin, ConfigTrace
from .schedule import ScheduleConfig
from src.res.model.core.model_path import ModelPath

__all__ = ['ModelConfig', 'ModelConfigOptions']


@dataclass
class ModelConfigOptions:
    start: int | None = None
    end: int | None = None
    stage: int = -1
    resume: int = -1
    selection: int = -1

class ModelConfig(BaseModelConfig):
    start_time: datetime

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
        self.lifecycle_options = training_options(
            kwargs.pop('training_mode', None), kwargs.pop('lifecycle_options', None))
        self.options = ModelConfigOptions(start, end, stage, resume, selection)
        self.model_config = BaseModelConfig(
            base_path, module=module, schedule_name=schedule_name, override=override,
            resume_saved_config=resume == 1, indent=indent , vb_level=vb_level, **kwargs)
        self.algo_config = self.model_config.generate_algo_config()
        validation.check_algorithm_inputs(self)
        assert self.base_path, self.base_path
        assert self.model_config.base_path is self.base_path, \
            f"{self.model_config.base_path} != {self.base_path}"
        assert self.algo_config.base_path is self.algo_config.base_path, \
            f"{self.algo_config.base_path} != {self.algo_config.base_path}"

    def __repr__(self):
        return f"{self.__class__.__name__}(base_path={self.base_path})"

    @property
    def device(self) -> Device:
        from src.proj.util.functional.device import Device
        return self.cached_properties.query(
            'device', lambda: Device(try_cuda=self.try_cuda, policy='cuda_then_raise')
        )

    @device.setter
    def device(self, value: Device) -> None:
        self.cached_properties.set('device', value)

    def apply_inference_device(self, stage: str) -> Device:
        """Replace ``device`` with the yaml policy for an inference stage (NN only)."""
        if self.try_cuda:
            from src.proj.util.functional.device import Device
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
        return factories.non_production_end(self)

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
        import torch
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
        import torch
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

    def print_out(self, color: str | None = None, vb_level: Base.lit.VerbosityLevel = 2, min_key_len: int = -1):
        from .display import print_config
        print_config(self, color, vb_level, min_key_len)
        return self
