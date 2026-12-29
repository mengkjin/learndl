"""Compatibility exports for src.res.model.runtime.config."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.config.config import (
        ModelConfig as ModelConfig,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.config.config': ('ModelConfig',),
})
