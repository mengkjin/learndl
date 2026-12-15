"""Public script execution, parameter, and locking interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .script_cmd import ScriptCmd as ScriptCmd
    from .script_lock import ScriptLockMultiple as ScriptLockMultiple
    from .fit_lock import (
        FitLock as FitLock,
        FitLockNN as FitLockNN,
    )
    from .script_tool import ScriptTool as ScriptTool
    from .result import ScriptResult as ScriptResult
    from .autorun import AutoRunTask as AutoRunTask
    from .task_record import TaskRecorder as TaskRecorder
    from .param_codec import (
        coerce_value as coerce_value,
        default_value as default_value,
        format_default as format_default,
        option_to_value as option_to_value,
        resolve_options as resolve_options,
        resolve_param_type as resolve_param_type,
        value_to_option as value_to_option,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.script_cmd': ('ScriptCmd',),
        '.script_lock': ('ScriptLockMultiple',),
        '.fit_lock': ('FitLock', 'FitLockNN'),
        '.script_tool': ('ScriptTool',),
        '.result': ('ScriptResult',),
        '.autorun': ('AutoRunTask',),
        '.task_record': ('TaskRecorder',),
        '.param_codec': ('coerce_value', 'default_value', 'format_default', 'option_to_value', 'resolve_options', 'resolve_param_type', 'value_to_option'),
    },
)
