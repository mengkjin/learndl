"""Compatibility alias for src.res.model.config.config."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.algorithm import AlgoConfig as AlgoConfig
    from src.res.model.config.schedule import ScheduleConfig as ScheduleConfig
    from src.res.model.config.config import (
        ModelConfig as ModelConfig,
        InputType as InputType,
        SampleMethod as SampleMethod,
        ShuffleOption as ShuffleOption,
        BaseModelConfig as BaseModelConfig,
        ModelConfigOptions as ModelConfigOptions,
    )

from src.res.model.config import config as _implementation

__all__ = ['ModelConfig', 'InputType', 'SampleMethod', 'ShuffleOption', 'BaseModelConfig', 'ModelConfigOptions']

sys.modules[__name__] = _implementation
