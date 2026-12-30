"""Terminal interaction and DirectCall commands."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.api.interaction.ask import AskFlag as AskFlag, AskFlagType as AskFlagType, AskFor as AskFor, LoopFlag as LoopFlag
    from src.api.interaction.session import GitHeadWatcher as GitHeadWatcher

__getattr__, __dir__, __all__ = lazy_exports(
    globals(), {
        'src.api.interaction.ask': ('AskFlag', 'AskFlagType', 'AskFor', 'LoopFlag'),
        'src.api.interaction.session': ('GitHeadWatcher',),
    },
)
