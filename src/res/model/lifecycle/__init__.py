"""Public model lifecycle interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .manager import (
        ModelLifecycle as ModelLifecycle,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.manager': ('ModelLifecycle',),
})
