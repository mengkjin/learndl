"""Public interfaces for project infrastructure."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

from .util.functional import mpl_config as _mpl_config  # noqa: F401

if TYPE_CHECKING:
    from .env.constant import Const as Const
    from .env.machine import MACHINE as MACHINE
    from .env.options import Options as Options
    from .env.path import PATH as PATH
    from .env.proj import Proj as Proj
    from .log import Logger as Logger
    from .db import (
        Save as Save,
        Load as Load,
        DB as DB,
    )
    from .cal import (
        CALENDAR as CALENDAR,
        Dates as Dates,
    )
    from . import bases as Base

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.env.machine': ('MACHINE',),
        '.env.path': ('PATH',),
        '.env.constant': ('Const',),
        '.env.proj': ('Proj',),
        '.env.options': ('Options',),
        '.log': ('Logger',),
        '.db': ('Save', 'Load', 'DB'),
        '.cal': ('CALENDAR', 'Dates'),
    },
    modules={'Base': '.bases'},
)
