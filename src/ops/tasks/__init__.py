"""Public script discovery, execution records, and task queue interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .autorun import AutoRunTask as AutoRunTask
    from .command import ScriptCmd as ScriptCmd
    from .script_tool import ScriptTool as ScriptTool
    from .script import (
        PathItem as PathItem,
        ScriptHeader as ScriptHeader,
        ScriptParamInput as ScriptParamInput,
        ScriptRunner as ScriptRunner,
        iter_runnable_scripts as iter_runnable_scripts,
    )
    from .database import TaskDatabase as TaskDatabase, TaskSubmissionConflict as TaskSubmissionConflict
    from .identity import runs_page_url as runs_page_url
    from .item import TaskItem as TaskItem
    from .queue import TaskQueue as TaskQueue
    from .recorder import BackendTaskRecorder as BackendTaskRecorder

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.autorun': ('AutoRunTask',),
        '.command': ('ScriptCmd',),
        '.script_tool': ('ScriptTool',),
        '.script': ('PathItem', 'ScriptHeader', 'ScriptParamInput', 'ScriptRunner', 'iter_runnable_scripts'),
        '.database': ('TaskDatabase', 'TaskSubmissionConflict'),
        '.identity': ('runs_page_url',),
        '.item': ('TaskItem',),
        '.queue': ('TaskQueue',),
        '.recorder': ('BackendTaskRecorder',),
    },
)
