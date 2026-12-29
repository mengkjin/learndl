"""Compatibility alias for src.data.transform.min_chars.tagged, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform.min_chars import tagged as _implementation

if TYPE_CHECKING:
    from src.data.transform.min_chars.tagged import (
        MinCharsTaggedUpdater as MinCharsTaggedUpdater,
        TAGS as TAGS,
        TAG_COLUMNS as TAG_COLUMNS,
        calc_min_chars_tag as calc_min_chars_tag,
    )

__all__ = ['MinCharsTaggedUpdater', 'TAGS', 'TAG_COLUMNS', 'calc_min_chars_tag']

sys.modules[__name__] = _implementation
