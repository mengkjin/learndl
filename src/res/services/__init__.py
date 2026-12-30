"""Separate output notification from research admission and checkpoint services."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .composition.outputs import batch_outputs as batch_outputs, output_saved as output_saved
    from .composition.research import services as services

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.composition.outputs': ('batch_outputs', 'output_saved'),
    '.composition.research': ('services',),
})
