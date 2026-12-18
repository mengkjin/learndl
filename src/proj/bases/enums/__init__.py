"""Export project, data, and research enums without loading unrelated modules."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .data import UpdateFlag as UpdateFlag, UpdateFlagList as UpdateFlagList, UpdateType as UpdateType
    from .proj import StderrType as StderrType, StdoutType as StdoutType, StrEnum as StrEnum
    from .research import (
        BoostModuleType as BoostModuleType,
        FittingEventType as FittingEventType,
        FmpType as FmpType,
        ModuleType as ModuleType,
        PortOptimCvxpySolver as PortOptimCvxpySolver,
        PortOptimEngine as PortOptimEngine,
        PortOptimProblem as PortOptimProblem,
        TestType as TestType,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.proj': ('StrEnum', 'StderrType', 'StdoutType'),
    '.research': (
        'ModuleType', 'BoostModuleType', 'TestType', 'FmpType', 'FittingEventType',
        'PortOptimProblem', 'PortOptimEngine', 'PortOptimCvxpySolver',
    ),
    '.data': ('UpdateType', 'UpdateFlag', 'UpdateFlagList'),
})
