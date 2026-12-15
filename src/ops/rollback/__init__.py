"""Cross-domain rollback with transactional verification."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .workflow import rollback_update as rollback_update

__getattr__, __dir__, __all__ = lazy_exports(globals(), {'.workflow': ('rollback_update',)})
