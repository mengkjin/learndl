"""Compatibility alias for src.res.derived.custom_index, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import custom_index as _implementation

if TYPE_CHECKING:
    from src.res.derived.custom_index import (
        CustomIndex as CustomIndex,
        CustomIndexMeta as CustomIndexMeta,
        CustomIndexName as CustomIndexName,
        CustomIndexUpdater as CustomIndexUpdater,
        DB_SRC as DB_SRC,
        MicroCap_400 as MicroCap_400,
        START_DATE as START_DATE,
    )

__all__ = ['CustomIndex', 'CustomIndexMeta', 'CustomIndexName', 'CustomIndexUpdater', 'DB_SRC', 'MicroCap_400', 'START_DATE']

sys.modules[__name__] = _implementation
