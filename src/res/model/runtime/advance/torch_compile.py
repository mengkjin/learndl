"""Compatibility alias for src.res.model.prediction.torch_compile."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.prediction.torch_compile import (
        CompileStage as CompileStage,
        TorchCompiler as TorchCompiler,
    )

from src.res.model.prediction import torch_compile as _implementation

__all__ = ['CompileStage', 'TorchCompiler']

sys.modules[__name__] = _implementation
