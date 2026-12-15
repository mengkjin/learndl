"""Terminal interaction and DirectCall commands."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .ask import AskFlag as AskFlag, AskFlagType as AskFlagType, AskFor as AskFor, LoopFlag as LoopFlag
    from .session import GitHeadWatcher as GitHeadWatcher

__getattr__, __dir__, __all__ = lazy_exports(
    globals(), {
        '.ask': ('AskFlag', 'AskFlagType', 'AskFor', 'LoopFlag'),
        '.session': ('GitHeadWatcher',),
    },
)
