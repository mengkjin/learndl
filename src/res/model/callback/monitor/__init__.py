"""Load monitor callbacks individually when selected."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .display import (
        CallbackTimer as CallbackTimer,
        StatusLogger as StatusLogger,
    )
    from .summary import (
        SummaryWriter as SummaryWriter,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.display': ('CallbackTimer', 'StatusLogger'),
    '.summary': ('SummaryWriter',),
})
