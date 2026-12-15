"""Low-level types, formatting, and file-independent utilities."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .types import (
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
        StrEnum as StrEnum,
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
    from src.shared.duration import (
        Elapsed as Elapsed,
        Since as Since,
    )
    from .silence import Silence as Silence
    from .output import (
        stdout as stdout,
        stderr as stderr,
        FormatStr as FormatStr,
    )
    from src.shared.singleton import (
        SingletonMeta as SingletonMeta,
        SingletonABCMeta as SingletonABCMeta,
        NoInstanceMeta as NoInstanceMeta,
    )
    from .htmls import (
        str_to_html as str_to_html,
        replace_ansi_sequences as replace_ansi_sequences,
        ansi_codes_to_span as ansi_codes_to_span,
        figure_to_base64 as figure_to_base64,
        dataframe_to_html as dataframe_to_html,
        figure_to_html as figure_to_html,
    )
    from .once import Once as Once
    from .trade_date import TradeDate as TradeDate
    from . import literals as lit

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.types': ('strPath', 'strPaths', 'PathsType', 'intNums', 'intDate', 'intDateNone', 'intDates', 'intDatesNone', 'ArrayLike', 'IterableLike', 'StrEnum', 'ALL', 'ANY', 'NONE', 'SELF', 'RANDOM', 'EQUAL', 'as_int_array', 'as_float_array', 'as_str_array'),
        'src.shared.duration': ('Elapsed', 'Since'),
        '.silence': ('Silence',),
        '.output': ('stdout', 'stderr', 'FormatStr'),
        'src.shared.singleton': ('SingletonMeta', 'SingletonABCMeta', 'NoInstanceMeta'),
        '.htmls': ('str_to_html', 'replace_ansi_sequences', 'ansi_codes_to_span', 'figure_to_base64', 'dataframe_to_html', 'figure_to_html'),
        '.once': ('Once',),
        '.trade_date': ('TradeDate',),
    },
    modules={'lit': '.literals'},
)
