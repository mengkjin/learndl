"""Compatibility alias for src.res.model.config.parameter_input."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.parameter_input import (
        default_parameters as default_parameters,
        get_config_dict as get_config_dict,
    )

from src.res.model.config import parameter_input as _implementation

__all__ = ['default_parameters', 'get_config_dict']

sys.modules[__name__] = _implementation
