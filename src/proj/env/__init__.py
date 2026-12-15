"""Machine identity, paths, and project preferences."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .machine import MACHINE as MACHINE
    from .path import PATH as PATH
    from .constant import Const as Const
    from .proj import Proj as Proj
    from .options import Options as Options

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.machine': ('MACHINE',),
        '.path': ('PATH',),
        '.constant': ('Const',),
        '.proj': ('Proj',),
        '.options': ('Options',),
    },
)
