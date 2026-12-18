"""Common base classes, types, and helpers used by project code."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.proj.core.types import (
        strPath as strPath,
        strPaths as strPaths,
        PathsType as PathsType,
        intNums as intNums,
        intDate as intDate,
        intDateNone as intDateNone,
        intDates as intDates,
        intDatesNone as intDatesNone,
        ArrayLike as ArrayLike,
        IterableLike as IterableLike,
        ALL as ALL,
        ANY as ANY,
        NONE as NONE,
        SELF as SELF,
        RANDOM as RANDOM,
        EQUAL as EQUAL,
        as_int_array as as_int_array,
        as_float_array as as_float_array,
        as_str_array as as_str_array,
    )
    from .enums import (
        StrEnum as StrEnum,
        StderrType as StderrType,
        StdoutType as StdoutType,
        ModuleType as ModuleType,
        BoostModuleType as BoostModuleType,
        TestType as TestType,
        FmpType as FmpType,
        FittingEventType as FittingEventType,
        PortOptimProblem as PortOptimProblem,
        PortOptimEngine as PortOptimEngine,
        PortOptimCvxpySolver as PortOptimCvxpySolver,
        UpdateType as UpdateType,
        UpdateFlag as UpdateFlag,
        UpdateFlagList as UpdateFlagList,
    )
    from src.proj.core import lit as lit
    from . import alias as alias
    from .classes import (
        CacheProps as CacheProps,
        BoundLogger as BoundLogger,
        FilteredIterable as FilteredIterable,
        FlattenDict as FlattenDict,
        Elapsed as Elapsed,
        Since as Since,
        Dates as Dates,
        BasicUpdater as BasicUpdater,
        UpdateMenuNode as UpdateMenuNode,
        SelectiveUpdateSupport as SelectiveUpdateSupport,
        resolve_force_range as resolve_force_range,
        ALL_UNDER_LABEL as ALL_UNDER_LABEL,
    )
    from .metas import (
        Singleton as Singleton,
        SingletonABC as SingletonABC,
        NoInstance as NoInstance,
    )
    from .properties import (
        empty as empty,
        shape as shape,
        max_of_date as max_of_date,
        min_of_date as min_of_date,
    )
    from .common import (
        ensure_secid as ensure_secid,
        ensure_date as ensure_date,
        ensure_feature as ensure_feature,
        ensure_name_list as ensure_name_list,
        ensure_path_list as ensure_path_list,
        ensure_int_list as ensure_int_list,
        ensure_npvalue as ensure_npvalue,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        'src.proj.core.types': ('strPath', 'strPaths', 'PathsType', 'intNums', 'intDate', 'intDateNone', 'intDates', 'intDatesNone', 'ArrayLike', 'IterableLike', 'ALL', 'ANY', 'NONE', 'SELF', 'RANDOM', 'EQUAL', 'as_int_array', 'as_float_array', 'as_str_array', 'StrEnum'),
        '.enums.proj': ('StderrType', 'StdoutType'),
        '.enums.research': ('ModuleType', 'BoostModuleType', 'TestType', 'FmpType', 'FittingEventType', 'PortOptimProblem', 'PortOptimEngine', 'PortOptimCvxpySolver'),
        '.enums.data': ('UpdateType', 'UpdateFlag', 'UpdateFlagList'),
        'src.proj.core': ('lit',),
        '.classes': ('CacheProps', 'BoundLogger', 'FilteredIterable', 'FlattenDict', 'Elapsed', 'Since', 'Dates', 'BasicUpdater', 'UpdateMenuNode', 'SelectiveUpdateSupport', 'resolve_force_range', 'ALL_UNDER_LABEL'),
        '.metas': ('Singleton', 'SingletonABC', 'NoInstance'),
        '.properties': ('empty', 'shape', 'max_of_date', 'min_of_date'),
        '.common': ('ensure_secid', 'ensure_date', 'ensure_feature', 'ensure_name_list', 'ensure_path_list', 'ensure_int_list', 'ensure_npvalue'),
    },
    modules={'alias': '.alias'},
)
