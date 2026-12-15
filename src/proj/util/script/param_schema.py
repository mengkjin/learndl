"""Compatibility import for the task script parameter schema."""
from __future__ import annotations

import sys

from src.tasks import param_schema as _implementation
from src.tasks.param_schema import ScriptParamSchema as ScriptParamSchema

__all__ = ['ScriptParamSchema']

sys.modules[__name__] = _implementation
