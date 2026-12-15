"""Public script discovery, execution records, and task queue interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .script import (
        PathItem as PathItem,
        ScriptHeader as ScriptHeader,
        ScriptParamInput as ScriptParamInput,
        ScriptRunner as ScriptRunner,
        iter_runnable_scripts as iter_runnable_scripts,
    )
    from .task import (
        TaskDatabase as TaskDatabase,
        TaskQueue as TaskQueue,
        TaskItem as TaskItem,
        TaskSubmissionConflict as TaskSubmissionConflict,
        runs_page_url as runs_page_url,
    )
    from .recorder import BackendTaskRecorder as BackendTaskRecorder

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.script': ('PathItem', 'ScriptHeader', 'ScriptParamInput', 'ScriptRunner', 'iter_runnable_scripts'),
        '.task': ('TaskDatabase', 'TaskQueue', 'TaskItem', 'TaskSubmissionConflict', 'runs_page_url'),
        '.recorder': ('BackendTaskRecorder',),
    },
)
