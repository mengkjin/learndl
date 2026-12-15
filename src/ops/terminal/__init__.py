"""Launch commands in the platform terminal."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .shell import Shell as Shell

__getattr__, __dir__, __all__ = lazy_exports(globals(), {'.shell': ('Shell',)})
