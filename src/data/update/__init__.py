"""Update contracts can be imported without loading any downloader."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.api.pkgs.custom import CustomDataUpdater as CustomDataUpdater
    from .updater import (
        CoreDataUpdater as CoreDataUpdater, SellsideDataUpdater as SellsideDataUpdater,
        JSDataUpdater as JSDataUpdater,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.updater': ('CoreDataUpdater', 'SellsideDataUpdater', 'JSDataUpdater'),
    'src.api.pkgs.custom': ('CustomDataUpdater',),
})
