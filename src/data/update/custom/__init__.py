"""Compatibility entry points for existing Custom callers and local extensions."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

from ..basic import BasicCustomUpdater as BasicCustomUpdater

if TYPE_CHECKING:
    from src.api.pkgs.custom import discover_updaters as discover_updaters

__getattr__, __dir__, _exports = lazy_exports(globals(), {
    'src.api.pkgs.custom': ('discover_updaters',),
})
__all__ = ['BasicCustomUpdater', 'discover_updaters']
